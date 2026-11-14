"""Fast long-file Qwen3-ASR inference on vLLM.

A long file is cut at pauses into chunks of at most ``max_sec`` seconds, and
every chunk becomes one vLLM request. vLLM batches the requests continuously,
so the GPU stays full whatever the mix of chunk lengths.

The prompt ends with ``language fa<asr_text>``, the exact prefix the Taraneh-Q
models were fine-tuned with, so the model writes the transcript from its first
token. Set ``language=None`` to let the model name the language itself.
"""

from __future__ import annotations

import os
import time

import numpy as np

from taraneh.longform import SAMPLE_RATE, Chunk, local_snapshot

WINDOW_SEC = 30.0
TRAINED_PREFIX = "language fa<asr_text>"
_AUDIO_TOKENS_PER_SEC = 13
_MIN_SAMPLES = SAMPLE_RATE // 2  # Qwen3-ASR needs at least half a second


def select_gpu(device: str) -> None:
    """Pin vLLM to one GPU. Call before torch or vLLM is imported."""
    if device.startswith("cuda:") and "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = device.split(":", 1)[1]


def _memory_fraction(want_gb: float) -> float:
    """Share of the GPU that vLLM may take: ``want_gb``, never more than what is free."""
    import torch

    free, total = torch.cuda.mem_get_info(0)
    gib = 1024**3
    usable = max(free / gib - 1.0, 1.0)
    # vLLM counts the fraction against the whole card, including memory other processes hold.
    in_use = (total - free) / gib
    return min((min(want_gb, usable) + in_use) / (total / gib), 0.95)


class FastQwen:
    """A Taraneh Qwen3-ASR model served by an in-process vLLM engine."""

    def __init__(
        self,
        checkpoint: str,
        device: str = "cuda:0",
        language: str | None = "fa",
        max_sec: float = WINDOW_SEC,
        max_new_tokens: int = 512,
        max_num_seqs: int = 256,
        gpu_memory_gb: float = 16.0,
    ):
        select_gpu(device)
        from qwen_asr import Qwen3ASRModel
        from qwen_asr.inference.utils import parse_asr_output

        started = time.perf_counter()
        self.max_sec = max_sec
        self.vad_device = "cuda:0"  # the one GPU select_gpu left visible
        self._parse = parse_asr_output
        # Files of up to WINDOW_SEC seconds arrive whole, whatever the chunk limit is.
        longest = max(max_sec, WINDOW_SEC)
        max_model_len = int(_AUDIO_TOKENS_PER_SEC * (longest + 1.0)) + 64 + max_new_tokens
        self.wrapper = Qwen3ASRModel.LLM(
            local_snapshot(checkpoint),
            max_new_tokens=max_new_tokens,
            dtype="bfloat16",
            max_model_len=max_model_len,
            max_num_seqs=max_num_seqs,
            gpu_memory_utilization=_memory_fraction(gpu_memory_gb),
            limit_mm_per_prompt={"audio": 1},
            enable_prefix_caching=False,
            mm_processor_cache_gb=0,
        )
        self.llm = self.wrapper.model
        self.sampling = self.wrapper.sampling_params
        prompt = self.wrapper._build_text_prompt(context="", force_language=None)
        self.forced = bool(language)
        if language:
            persian = language.lower() in {"fa", "persian", "farsi"}
            prompt += TRAINED_PREFIX if persian else f"language {language}<asr_text>"
        self.prompt = prompt
        self.load_seconds = time.perf_counter() - started

    def transcribe_chunks(self, chunks: list[Chunk], batch_size: int = 0) -> list[str]:
        """Transcribe chunks. Returns one text per chunk, in order.

        ``batch_size`` is not used: vLLM schedules the requests itself, up to
        ``max_num_seqs`` at a time.
        """
        if not chunks:
            return []
        requests = []
        for chunk in chunks:
            wav = chunk.wav
            if len(wav) < _MIN_SAMPLES:
                wav = np.pad(wav, (0, _MIN_SAMPLES - len(wav)))
            requests.append({"prompt": self.prompt, "multi_modal_data": {"audio": [wav]}})
        outputs = self.llm.generate(requests, sampling_params=self.sampling, use_tqdm=False)
        texts = []
        for out in outputs:
            raw = out.outputs[0].text
            _, text = self._parse(raw, user_language="Persian" if self.forced else None)
            texts.append(text.strip())
        return texts
