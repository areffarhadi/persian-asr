#!/usr/bin/env python3
"""Fast inference for Taraneh-WLarge and Taraneh-Q1.7B on audio of any length.

One long recording:

    python scripts/transcribe_fast.py --model Taraneh-WLarge --audio lecture.mp3 --output_dir results/lecture

A folder or a manifest:

    python scripts/transcribe_fast.py --model Taraneh-Q1.7B --manifest manifests/test.csv --output_dir results/q17

Whisper models run on the OpenAI Whisper toolkit, Qwen models on vLLM. In a
file longer than 30 seconds, voice-activity detection takes out the long
silences, the speech is cut at pauses into chunks of at most 20 seconds, and
all chunks are decoded in large GPU batches. The other Taraneh models work
with the same command.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _timestamp(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def _write_srt(path: Path, segments: list[dict]) -> None:
    lines = []
    for number, seg in enumerate((s for s in segments if s["text"]), start=1):
        lines += [str(number), f"{_timestamp(seg['start'])} --> {_timestamp(seg['end'])}", seg["text"], ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description="Fast Taraneh inference for audio of any length")
    p.add_argument("--model", required=True, help="Taraneh-WLarge, Taraneh-Q1.7B, another Taraneh name, or a checkpoint")
    p.add_argument("--manifest", type=str, help="CSV with a path column, and a text column when references exist")
    p.add_argument("--audio", type=str, help="One audio file, or a folder of audio files")
    p.add_argument("--output_dir", type=str, default="results")
    p.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="GPU, numbered as in nvidia-smi. A Whisper model can use several: cuda:0,cuda:1.",
    )
    p.add_argument(
        "--batch_size",
        type=int,
        default=0,
        help="Whisper only. Chunks decoded together. 0 picks a size from the free GPU memory.",
    )
    p.add_argument(
        "--max_chunk_sec",
        type=float,
        default=20.0,
        help="Longest chunk cut from a long file. The models were trained on segments of 10 to 20 seconds.",
    )
    p.add_argument(
        "--search_sec",
        type=float,
        default=10.0,
        help="How far back from the chunk limit to look for the quietest point to cut at.",
    )
    p.add_argument(
        "--vad",
        choices=("silero", "energy", "none"),
        default="silero",
        help="How speech is found in files longer than one chunk. silero keeps voice only. "
        "energy only drops silence, so it keeps music. none cuts at quiet points and drops nothing.",
    )
    p.add_argument(
        "--bridge_sec",
        type=float,
        default=0.0,
        help="A chunk may continue across a removed silence shorter than this. 0 ends the chunk there.",
    )
    p.add_argument(
        "--silence_db",
        type=float,
        default=-60.0,
        help="Chunks that never rise above this level (dB re full scale) are skipped. 0 keeps every chunk.",
    )
    p.add_argument(
        "--language",
        type=str,
        default="fa",
        help="Qwen only. fa starts the answer with the training prefix. auto lets the model name the language.",
    )
    p.add_argument("--gpu_memory_gb", type=float, default=16.0, help="Qwen only. GPU memory vLLM may take.")
    p.add_argument("--max_num_seqs", type=int, default=256, help="Qwen only. Chunks vLLM decodes at once.")
    p.add_argument("--workers", type=int, default=8, help="Threads that read and resample audio.")
    p.add_argument("--save_txt", action="store_true", help="Also write one .txt and one .srt per audio file.")
    args = p.parse_args()

    # Number the GPUs the way nvidia-smi does.
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

    from taraneh.models import resolve_model

    spec = resolve_model(args.model)
    if spec["family"] == "qwen":
        # vLLM reads the GPU choice from the environment, before torch starts.
        from taraneh.qwen_fast import select_gpu

        if "," in args.device:
            raise SystemExit("A Qwen model runs on one GPU. Pass a single --device.")
        select_gpu(args.device)
        device = "cuda:0"
    else:
        device = args.device
    if spec["family"] == "whisper" and args.max_chunk_sec > 30.0:
        raise SystemExit("Whisper reads at most 30 seconds. Lower --max_chunk_sec.")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    from taraneh.fast import load_engine, transcribe_files
    from taraneh.inputs import collect_inputs

    rows = collect_inputs(args.manifest, args.audio)
    paths = rows["path"].tolist()
    print(f"Model: {spec['name']} ({spec['family']}) <- {spec['checkpoint']}")
    print(f"Files: {len(paths)}")

    language = None if args.language.lower() in {"", "auto", "none"} else args.language
    if spec["family"] == "qwen":
        engine = load_engine(
            spec,
            device=device,
            language=language,
            max_sec=args.max_chunk_sec,
            gpu_memory_gb=args.gpu_memory_gb,
            max_num_seqs=args.max_num_seqs,
        )
    else:
        engine = load_engine(spec, device=device, language=language)
    print(f"Model loaded in {engine.load_seconds:.1f} s")

    results, stats = transcribe_files(
        engine,
        paths,
        max_sec=args.max_chunk_sec,
        search_sec=args.search_sec,
        batch_size=args.batch_size,
        workers=args.workers,
        silence_db=args.silence_db if args.silence_db < 0 else None,
        vad=args.vad,
        bridge_sec=args.bridge_sec,
    )

    import pandas as pd

    dest = Path(args.output_dir)
    dest.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "path": rows["path"],
            "original_text": rows["text"],
            "generated_text": [r.text for r in results],
        }
    ).to_csv(dest / "inference_results.csv", index=False)
    with (dest / "segments.jsonl").open("w", encoding="utf-8") as f:
        for r in results:
            record = {"path": r.path, "duration": round(r.duration, 2), "text": r.text, "segments": r.segments}
            if r.error:
                record["error"] = r.error
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    if args.save_txt:
        for number, r in enumerate(results):
            if r.error:
                continue
            stem = f"{number:05d}_{Path(r.path).stem}" if len(results) > 1 else Path(r.path).stem
            (dest / f"{stem}.txt").write_text(r.text + "\n", encoding="utf-8")
            _write_srt(dest / f"{stem}.srt", r.segments)

    print(f"Wrote {dest / 'inference_results.csv'} and {dest / 'segments.jsonl'}")
    print(
        f"Audio: {stats.audio_seconds / 60:.1f} min in {stats.chunks} chunks. "
        f"Transcribed in {stats.wall_seconds:.1f} s, {stats.speed:.0f}x real time."
    )
    if len(results) == 1 and not args.manifest:
        print(results[0].text)


if __name__ == "__main__":
    main()
