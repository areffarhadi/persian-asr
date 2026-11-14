"""Fast long-file Whisper inference on the OpenAI Whisper toolkit.

The Hugging Face checkpoint is converted once to the OpenAI ``.pt`` format and
kept in ``~/.cache/taraneh/openai/``. That file also loads with the stock
toolkit: ``whisper.load_model("/path/to/Taraneh-WLarge.pt")``.

The model, the log-mel front end, the tokenizer and the token rules are the
toolkit's. Decoding is greedy, Persian forced, no timestamp tokens, which is
how the Taraneh Whisper models were trained. What is changed is speed:

1. The weights are float16 on the GPU. The stock toolkit keeps float32
   weights and casts every weight matrix to float16 on every forward call.
2. Log-mel features are computed on the GPU for a whole batch, each chunk
   normalized on its own, as in training.
3. The greedy loop in ``FastWhisper.greedy`` replaces ``whisper.decode``. It
   picks the same tokens, and it is built around the one thing that limits a
   large batch: every decoding step reads the cross-attention keys and
   values of all 32 layers. So the loop computes them once in the layout the
   attention kernel wants and stops reading the rows that have finished.
4. Chunks are decoded longest first, so the rows of a batch finish together.

The loop always attends to all 1500 encoder frames. Reading only the frames
that hold audio would be faster, but the decoder leans on the last second of
the padded frames and writes garbage without them.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np

from taraneh.longform import SAMPLE_RATE, Chunk, local_snapshot

WINDOW_SEC = 30.0
_N_SAMPLES = int(WINDOW_SEC * SAMPLE_RATE)
_ENCODER_BATCH = 32
_CACHE = Path.home() / ".cache" / "taraneh" / "openai"

# Hugging Face parameter names -> OpenAI Whisper parameter names.
_RENAMES = (
    ("layers.", "blocks."),
    (".self_attn_layer_norm.", ".attn_ln."),
    (".encoder_attn_layer_norm.", ".cross_attn_ln."),
    (".final_layer_norm.", ".mlp_ln."),
    (".self_attn.q_proj.", ".attn.query."),
    (".self_attn.k_proj.", ".attn.key."),
    (".self_attn.v_proj.", ".attn.value."),
    (".self_attn.out_proj.", ".attn.out."),
    (".encoder_attn.q_proj.", ".cross_attn.query."),
    (".encoder_attn.k_proj.", ".cross_attn.key."),
    (".encoder_attn.v_proj.", ".cross_attn.value."),
    (".encoder_attn.out_proj.", ".cross_attn.out."),
    (".fc1.", ".mlp.0."),
    (".fc2.", ".mlp.2."),
    ("encoder.layer_norm.", "encoder.ln_post."),
    ("decoder.layer_norm.", "decoder.ln."),
    ("decoder.embed_tokens.", "decoder.token_embedding."),
    ("encoder.embed_positions.weight", "encoder.positional_embedding"),
    ("decoder.embed_positions.weight", "decoder.positional_embedding"),
)


def _openai_key(key: str) -> str | None:
    if key.startswith("proj_out."):
        return None  # tied to the token embedding in both toolkits
    key = key.removeprefix("model.")
    for old, new in _RENAMES:
        key = key.replace(old, new)
    return key


def _is_layer_norm(key: str) -> bool:
    return key.rsplit(".", 2)[-2] in {"attn_ln", "cross_attn_ln", "mlp_ln", "ln_post", "ln"}


def _hf_snapshot(checkpoint: str) -> Path:
    patterns = ["config.json", "*.safetensors", "*.safetensors.index.json", "pytorch_model.bin"]
    return Path(local_snapshot(checkpoint, allow_patterns=patterns))


def _hf_state_dict(folder: Path) -> dict:
    import torch

    shards = sorted(folder.glob("*.safetensors"))
    if shards:
        from safetensors.torch import load_file

        state = {}
        for shard in shards:
            state.update(load_file(str(shard)))
        return state
    return torch.load(folder / "pytorch_model.bin", map_location="cpu", weights_only=True)


def convert_to_openai(checkpoint: str, output: str | Path | None = None, force: bool = False) -> Path:
    """Convert a Hugging Face Whisper checkpoint to an OpenAI Whisper ``.pt`` file.

    Returns the path of the converted file. A path that already ends in
    ``.pt`` is taken to be converted and is returned as it is.
    """
    import torch

    if str(checkpoint).endswith(".pt") and Path(checkpoint).is_file():
        return Path(checkpoint)
    if output is None:
        folder = Path(checkpoint)
        tag = str(folder.resolve()).strip("/") if folder.is_dir() else checkpoint
        output = _CACHE / (tag.replace("/", "--") + ".pt")
    output = Path(output)
    if output.exists() and not force:
        return output

    from whisper.model import ModelDimensions, Whisper

    print(f"Converting {checkpoint} to the OpenAI Whisper format (one time) -> {output}", flush=True)
    folder = _hf_snapshot(checkpoint)
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    dims = ModelDimensions(
        n_mels=config["num_mel_bins"],
        n_audio_ctx=config["max_source_positions"],
        n_audio_state=config["d_model"],
        n_audio_head=config["encoder_attention_heads"],
        n_audio_layer=config["encoder_layers"],
        n_vocab=config["vocab_size"],
        n_text_ctx=config["max_target_positions"],
        n_text_state=config["d_model"],
        n_text_head=config["decoder_attention_heads"],
        n_text_layer=config["decoder_layers"],
    )
    state = {}
    for key, tensor in _hf_state_dict(folder).items():
        new_key = _openai_key(key)
        if new_key is not None:
            state[new_key] = tensor
    # A strict load proves every tensor found its place and none is missing.
    Whisper(dims).load_state_dict(state, strict=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(".pt.partial")
    # float16 halves the file and the load time. Layer norms stay float32,
    # because the toolkit runs them in float32.
    packed = {k: v.float() if _is_layer_norm(k) else v.half() for k, v in state.items()}
    torch.save({"dims": dims.__dict__, "model_state_dict": packed}, partial)
    partial.replace(output)
    return output


class FastWhisper:
    """A Taraneh Whisper model loaded for batched decoding of 30-second chunks."""

    def __init__(self, checkpoint: str, device: str = "cuda:0", language: str = "fa"):
        import torch
        import whisper
        from whisper.model import ModelDimensions, Whisper
        from whisper.tokenizer import get_tokenizer

        self.torch = torch
        self.whisper = whisper
        self.device = torch.device(device)
        self.vad_device = device
        self.half = self.device.type == "cuda"
        self.language = language

        path = convert_to_openai(checkpoint)
        started = time.perf_counter()
        blob = torch.load(path, map_location="cpu", weights_only=True)
        dims = ModelDimensions(**blob["dims"])
        # skip_init: the random initial weights would be overwritten at once.
        saved = (torch.nn.init.kaiming_uniform_, torch.nn.init.uniform_, torch.nn.init.normal_)
        noop = lambda tensor, *a, **k: tensor  # noqa: E731
        torch.nn.init.kaiming_uniform_ = torch.nn.init.uniform_ = torch.nn.init.normal_ = noop
        try:
            model = Whisper(dims)
        finally:
            torch.nn.init.kaiming_uniform_, torch.nn.init.uniform_, torch.nn.init.normal_ = saved
        if self.half:
            model.half()
            # The toolkit's LayerNorm computes in float32 and casts back.
            for module in model.modules():
                if isinstance(module, torch.nn.LayerNorm):
                    module.float()
        model.load_state_dict(blob["model_state_dict"], strict=True)
        del blob
        model.to(self.device).eval()
        self.model = model
        self.dims = dims
        self.tokenizer = get_tokenizer(
            model.is_multilingual, num_languages=model.num_languages, language=language, task="transcribe"
        )
        self.options = whisper.DecodingOptions(
            task="transcribe",
            language=language,
            temperature=0.0,
            without_timestamps=True,
            fp16=self.half,
        )
        self._filters = whisper.audio.mel_filters(self.device, dims.n_mels)
        self._window = torch.hann_window(whisper.audio.N_FFT, device=self.device)
        self._prepare_greedy()
        self.load_seconds = time.perf_counter() - started

    def _prepare_greedy(self) -> None:
        """Take the prompt and the token rules from the toolkit's own decoding task."""
        torch = self.torch
        from whisper.decoding import DecodingTask, SuppressBlank, SuppressTokens

        task = DecodingTask(self.model, self.options)
        self.prompt = torch.tensor(task.initial_tokens, device=self.device)
        self.sample_len = task.sample_len
        self.eot = self.tokenizer.eot
        never = torch.zeros(self.dims.n_vocab, device=self.device)
        first = torch.zeros(self.dims.n_vocab, device=self.device)
        for rule in task.logit_filters:
            if isinstance(rule, SuppressTokens):
                never[list(rule.suppress_tokens)] = -float("inf")
            elif isinstance(rule, SuppressBlank):
                first[self.tokenizer.encode(" ") + [self.eot]] = -float("inf")
            else:
                raise RuntimeError(f"Token rule {type(rule).__name__} is not handled by the fast loop.")
        self._never = never
        self._first = never + first

    def log_mel(self, wavs: list[np.ndarray]):
        """Whisper log-mel features for a batch, each row padded to 30 s and normalized on its own."""
        torch = self.torch
        audio = self.whisper.audio
        batch = np.zeros((len(wavs), _N_SAMPLES), dtype=np.float32)
        for row, wav in enumerate(wavs):
            n = min(len(wav), _N_SAMPLES)
            batch[row, :n] = wav[:n]
        x = torch.from_numpy(batch).to(self.device, non_blocking=True)
        stft = torch.stft(x, audio.N_FFT, audio.HOP_LENGTH, window=self._window, return_complex=True)
        power = stft[..., :-1].abs() ** 2
        mel = self._filters @ power
        log_spec = torch.clamp(mel, min=1e-10).log10()
        peak = log_spec.amax(dim=(1, 2), keepdim=True)
        log_spec = torch.maximum(log_spec, peak - 8.0)
        return (log_spec + 4.0) / 4.0

    def encode(self, wavs: list[np.ndarray]):
        """Encoder output for a batch of chunks, shape (batch, 1500, width)."""
        torch = self.torch
        parts = []
        for start in range(0, len(wavs), _ENCODER_BATCH):
            mel = self.log_mel(wavs[start : start + _ENCODER_BATCH])
            parts.append(self.model.encoder(mel.half() if self.half else mel))
        return parts[0] if len(parts) == 1 else torch.cat(parts)

    def greedy(self, audio_features) -> list[list[int]]:
        """Greedy decoding of a batch. Returns the text tokens of every row.

        Order the rows longest first: the loop keeps only the leading rows
        that are still writing, so finished rows at the end cost nothing.
        """
        torch = self.torch
        sdpa = torch.nn.functional.scaled_dot_product_attention
        decoder = self.model.decoder
        blocks = decoder.blocks
        heads = blocks[0].attn.n_head
        width = self.dims.n_text_state
        head_dim = width // heads
        batch = audio_features.shape[0]
        dtype = audio_features.dtype

        def split(x):  # (rows, tokens, width) -> (rows, heads, tokens, head_dim)
            return x.view(x.shape[0], x.shape[1], heads, head_dim).transpose(1, 2)

        def join(x):
            return x.transpose(1, 2).reshape(x.shape[0], x.shape[2], width)

        cross = [
            (
                split(block.cross_attn.key(audio_features)).contiguous(),
                split(block.cross_attn.value(audio_features)).contiguous(),
            )
            for block in blocks
        ]
        n_prompt = len(self.prompt)
        limit = n_prompt + self.sample_len
        self_k = [torch.empty(batch, heads, limit, head_dim, dtype=dtype, device=self.device) for _ in blocks]
        self_v = [torch.empty(batch, heads, limit, head_dim, dtype=dtype, device=self.device) for _ in blocks]
        tokens = torch.full((batch, limit), self.eot, dtype=torch.long, device=self.device)
        tokens[:, :n_prompt] = self.prompt
        done = torch.zeros(batch, dtype=torch.bool, device=self.device)
        embedding = decoder.token_embedding.weight
        positions = decoder.positional_embedding

        rows = batch  # rows [0, rows) are still writing
        start, end = 0, n_prompt
        for step in range(self.sample_len):
            x = (embedding[tokens[:rows, start:end]] + positions[start:end]).to(dtype)
            for index, block in enumerate(blocks):
                h = block.attn_ln(x)
                self_k[index][:rows, :, start:end] = split(block.attn.key(h))
                self_v[index][:rows, :, start:end] = split(block.attn.value(h))
                attended = sdpa(
                    split(block.attn.query(h)),
                    self_k[index][:rows, :, :end],
                    self_v[index][:rows, :, :end],
                    is_causal=end - start > 1,
                )
                x = x + block.attn.out(join(attended))
                h = block.cross_attn_ln(x)
                keys, values = cross[index]
                attended = sdpa(split(block.cross_attn.query(h)), keys[:rows], values[:rows])
                x = x + block.cross_attn.out(join(attended))
                x = x + block.mlp(block.mlp_ln(x))
            logits = (decoder.ln(x[:, -1]) @ embedding.T).float()
            logits += self._first if step == 0 else self._never
            chosen = logits.argmax(dim=-1)
            chosen = torch.where(done[:rows], self.eot, chosen)
            done[:rows] |= chosen == self.eot
            if end < limit:
                tokens[:rows, end] = chosen
            writing = torch.nonzero(~done[:rows])
            if writing.numel() == 0:
                break
            rows = int(writing[-1]) + 1
            start, end = end, end + 1
            if end > limit:
                break

        out = []
        for row in tokens[:, n_prompt:].tolist():
            out.append(row[: row.index(self.eot)] if self.eot in row else row)
        return out

    def decode_batch(self, wavs: list[np.ndarray], fast: bool = True) -> list[str]:
        """Transcribe chunks that are ordered longest first.

        ``fast=False`` runs the toolkit's ``whisper.decode`` in place of the
        fast loop. Both pick the same tokens.
        """
        torch = self.torch
        with torch.inference_mode():
            features = self.encode(wavs)
            if not fast:
                return [r.text.strip() for r in self.whisper.decode(self.model, features, self.options)]
            rows = self.greedy(features)
        return [self.tokenizer.decode(row).strip() for row in rows]

    def auto_batch_size(self) -> int:
        """Batch size that fits the free GPU memory: about a quarter of a gigabyte per chunk."""
        torch = self.torch
        if self.device.type != "cuda":
            return 4
        free, _ = torch.cuda.mem_get_info(self.device)
        return int(min(max(free / 2**30 * 0.7 / 0.3, 8), 128))

    def drain(self, chunks: list[Chunk], work: "_Work", texts: list[str], batch_size: int = 0, fast: bool = True) -> None:
        """Decode batches from ``work`` until none are left, writing into ``texts``."""
        torch = self.torch
        size = batch_size if batch_size > 0 else self.auto_batch_size()
        while True:
            ids = work.take(size)
            if not ids:
                return
            while ids:
                try:
                    out = self.decode_batch([chunks[i].wav for i in ids[:size]], fast=fast)
                except torch.cuda.OutOfMemoryError:
                    if size == 1:
                        raise
                    torch.cuda.empty_cache()
                    size = max(1, size // 2)
                    print(f"GPU out of memory on {self.device}. Batch size is now {size}.", flush=True)
                    continue
                for i, text in zip(ids[:size], out):
                    texts[i] = text
                ids = ids[size:]

    def transcribe_chunks(self, chunks: list[Chunk], batch_size: int = 0, fast: bool = True) -> list[str]:
        """Transcribe chunks of at most 30 seconds. Returns one text per chunk, in order.

        ``batch_size`` 0 picks a size from the free GPU memory.
        """
        texts = [""] * len(chunks)
        self.drain(chunks, _Work(chunks), texts, batch_size, fast)
        return texts


class _Work:
    """Chunk indices, longest first, handed out in batches to one or more GPUs.

    Longest first means the rows of a batch finish together, and an
    out-of-memory error shows on the first batch.
    """

    def __init__(self, chunks: list[Chunk]):
        self.order = sorted(range(len(chunks)), key=lambda i: len(chunks[i].wav), reverse=True)
        self.position = 0
        self.lock = threading.Lock()

    def take(self, count: int) -> list[int]:
        with self.lock:
            ids = self.order[self.position : self.position + count]
            self.position += len(ids)
            return ids


class FastWhisperPool:
    """The same model on several GPUs. Each GPU takes batches from one shared queue."""

    def __init__(self, checkpoint: str, devices: list[str], language: str = "fa"):
        started = time.perf_counter()
        self.engines = [FastWhisper(checkpoint, device=d, language=language) for d in devices]
        self.vad_device = devices[0]
        self.load_seconds = time.perf_counter() - started

    def transcribe_chunks(self, chunks: list[Chunk], batch_size: int = 0, fast: bool = True) -> list[str]:
        texts = [""] * len(chunks)
        work = _Work(chunks)
        errors: list[BaseException] = []

        def run(engine: FastWhisper) -> None:
            try:
                engine.drain(chunks, work, texts, batch_size, fast)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=run, args=(engine,)) for engine in self.engines]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if errors:
            raise errors[0]
        return texts
