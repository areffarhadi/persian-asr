"""Shared driver for the fast long-file engines."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from taraneh.longform import iter_chunk_groups, join_chunk_texts, set_vad_device


@dataclass
class FileResult:
    path: str
    text: str = ""
    duration: float = 0.0
    segments: list[dict] = field(default_factory=list)
    error: str | None = None


@dataclass
class RunStats:
    files: int = 0
    chunks: int = 0
    audio_seconds: float = 0.0
    wall_seconds: float = 0.0

    @property
    def speed(self) -> float:
        """Seconds of audio transcribed per second of wall time."""
        return self.audio_seconds / self.wall_seconds if self.wall_seconds > 0 else 0.0


def load_engine(spec: dict, device: str = "cuda:0", language: str | None = "fa", max_sec: float | None = None, **kwargs):
    """Build the fast engine for a model spec from ``taraneh.models.resolve_model``.

    ``device`` may list several GPUs for a Whisper model, as in ``cuda:0,cuda:1``.
    """
    if spec["family"] == "qwen":
        from taraneh.qwen_fast import WINDOW_SEC, FastQwen

        return FastQwen(spec["checkpoint"], device=device, language=language, max_sec=max_sec or WINDOW_SEC, **kwargs)
    from taraneh.whisper_openai import FastWhisper, FastWhisperPool

    devices = [d.strip() for d in device.split(",") if d.strip()]
    if len(devices) > 1:
        return FastWhisperPool(spec["checkpoint"], devices, language=language or "fa", **kwargs)
    return FastWhisper(spec["checkpoint"], device=devices[0], language=language or "fa", **kwargs)


def transcribe_files(
    engine,
    paths: list[str],
    max_sec: float = 20.0,
    search_sec: float = 10.0,
    batch_size: int = 0,
    workers: int = 8,
    group_audio_sec: float = 7200.0,
    silence_db: float | None = -60.0,
    vad: str = "silero",
    bridge_sec: float = 0.0,
    whole_sec: float = 30.0,
    progress: bool = True,
) -> tuple[list[FileResult], RunStats]:
    """Transcribe audio files of any length. Returns one result per path, in order."""
    results = [FileResult(path=p) for p in paths]
    stats = RunStats(files=len(paths))
    # Voice-activity detection runs on the engine's GPU: about 0.3 s per hour of audio.
    set_vad_device(getattr(engine, "vad_device", "cpu"))
    started = time.perf_counter()
    done_files = 0
    for chunks, errors, durations in iter_chunk_groups(
        paths, max_sec, search_sec, group_audio_sec, workers, silence_db, vad, bridge_sec, whole_sec
    ):
        for index, message in errors.items():
            results[index].error = message
            results[index].text = "ERROR"
            print(f"Error reading {paths[index]}: {message}", flush=True)
        for index, seconds in durations.items():
            results[index].duration = seconds
            stats.audio_seconds += seconds
        texts = engine.transcribe_chunks(chunks, batch_size)
        for chunk, text in zip(chunks, texts):
            results[chunk.file_index].segments.append(
                {"start": round(chunk.start, 2), "end": round(chunk.end, 2), "text": text}
            )
        for index in durations:
            results[index].text = join_chunk_texts([s["text"] for s in results[index].segments])
        stats.chunks += len(chunks)
        done_files += len(errors) + len(durations)
        if progress:
            elapsed = time.perf_counter() - started
            print(
                f"{done_files}/{len(paths)} files, {stats.audio_seconds / 60:.1f} min of audio "
                f"in {elapsed:.1f} s ({stats.audio_seconds / max(elapsed, 1e-9):.0f}x real time)",
                flush=True,
            )
    stats.wall_seconds = time.perf_counter() - started
    return results, stats
