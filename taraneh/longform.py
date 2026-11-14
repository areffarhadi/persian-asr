"""Read any audio file and cut long recordings into model-sized chunks.

Both fast engines work the same way on a long file. A voice-activity detector
finds the speech, long silences are taken out, and the speech is packed into
chunks no longer than the model's window. Every chunk from every file goes
into one pool, and the pool is decoded in large GPU batches.

Taking the silence out is not optional for the Taraneh models. They were
fine-tuned on single utterances, so a chunk that holds a few seconds of
silence makes them stop writing at the silence and drop the speech after it,
and a chunk that holds only silence or noise makes them write an invented
sentence. A file that already fits in one window is decoded whole, as the
original scripts do.
"""

from __future__ import annotations

import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

SAMPLE_RATE = 16000
_FRAME = 320  # 20 ms at 16 kHz


@dataclass
class Chunk:
    file_index: int
    start: float  # seconds from the start of the file
    end: float
    wav: np.ndarray  # mono float32, 16 kHz


def _resample(data: np.ndarray, orig_sr: int) -> np.ndarray:
    try:
        import soxr

        return soxr.resample(data, orig_sr, SAMPLE_RATE).astype(np.float32, copy=False)
    except ImportError:
        from math import gcd

        from scipy.signal import resample_poly

        factor = gcd(orig_sr, SAMPLE_RATE)
        return resample_poly(data, SAMPLE_RATE // factor, orig_sr // factor).astype(np.float32)


def _read_soundfile(path: str) -> np.ndarray:
    import soundfile as sf

    data, sr = sf.read(path, dtype="float32", always_2d=True)
    data = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
    return data if sr == SAMPLE_RATE else _resample(data, sr)


def _read_av(path: str) -> np.ndarray:
    import av

    parts = []
    with av.open(path) as container:
        stream = next(s for s in container.streams if s.type == "audio")
        resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                parts.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):
            parts.append(out.to_ndarray().reshape(-1))
    if not parts:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(parts).astype(np.float32) / 32768.0


def _read_ffmpeg(path: str) -> np.ndarray:
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-f", "s16le", "-ac", "1", "-ar", str(SAMPLE_RATE), "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def read_audio(path: str | Path) -> np.ndarray:
    """Decode a file to mono float32 at 16 kHz.

    libsndfile handles WAV, FLAC, OGG and MP3. Anything else (M4A, MP4, WebM,
    video files) goes to PyAV, then to an ffmpeg binary when one is on PATH.
    """
    path = str(path)
    errors = []
    try:
        return _read_soundfile(path)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"soundfile: {exc}")
    try:
        return _read_av(path)
    except ImportError:
        errors.append("PyAV is not installed (pip install av)")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"PyAV: {exc}")
    if shutil.which("ffmpeg"):
        try:
            return _read_ffmpeg(path)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"ffmpeg: {exc}")
    raise RuntimeError(f"Cannot read {path}. " + " | ".join(errors))


def _frame_energy(wav: np.ndarray, smooth_frames: int) -> np.ndarray:
    """Mean absolute level per 20 ms frame, smoothed over ``smooth_frames``."""
    n = len(wav) // _FRAME
    level = np.abs(wav[: n * _FRAME]).reshape(n, _FRAME).mean(axis=1)
    if smooth_frames > 1 and n >= smooth_frames:
        kernel = np.ones(smooth_frames, dtype=np.float32) / smooth_frames
        level = np.convolve(level, kernel, mode="same")
    return level


def cut_points(wav: np.ndarray, max_sec: float, search_sec: float, pause_ms: float = 200.0) -> list[int]:
    """Sample positions that split ``wav`` into pieces no longer than ``max_sec``.

    The pieces are made about equal, so a 23-second stretch becomes two
    pieces of about 11 seconds, not 20 and 3. Each cut is the quietest
    ``pause_ms`` stretch within ``search_sec / 2`` of the even split point, so
    it lands in a pause between words whenever the speaker leaves one. The
    returned list starts at 0 and ends at len(wav).
    """
    total = len(wav)
    max_len = int(max_sec * SAMPLE_RATE)
    if total <= max_len:
        return [0, total]
    level = _frame_energy(wav, max(1, int(round(pause_ms / 20.0))))
    half = int(search_sec * SAMPLE_RATE / 2)
    pieces = -(-total // max_len)
    cuts = [0]
    start = 0
    for left in range(pieces - 1, 0, -1):  # pieces still to come after this cut
        target = start + (total - start) // (left + 1)
        lo = max(start + _FRAME, target - half, total - left * max_len)
        hi = min(start + max_len, target + half, total - _FRAME)
        first, last = lo // _FRAME, min(hi // _FRAME, len(level) - 1)
        if last > first:
            cut = (first + int(np.argmin(level[first : last + 1]))) * _FRAME + _FRAME // 2
        else:
            cut = lo
        cut = min(max(cut, lo), max(hi, lo))
        cuts.append(cut)
        start = cut
    cuts.append(total)
    return cuts


_VAD_WINDOW = 512  # samples per Silero window, 32 ms
_VAD_STREAM = 937  # windows per parallel stream, about 30 s
_VAD_WARMUP = 16  # windows of earlier audio that prime each stream
_VAD_BOOST = 10.0 ** (30.0 / 20.0)  # gain of the second, louder pass
_vad_local = threading.local()
_vad_device = "cpu"


def set_vad_device(device: str) -> None:
    """Run Silero VAD on this device. On a GPU an hour of audio takes about 0.3 s, on one CPU core about 4 s."""
    global _vad_device
    _vad_device = device


def _silero_probabilities(wav: np.ndarray) -> np.ndarray:
    """Speech probability for every 32 ms window, from Silero VAD.

    Silero is a recurrent model that reads one window at a time. To make it
    fast, the recording is split into 30-second streams that advance together
    as one batch, so a recording of any length costs about 950 model calls.

    Silero misses speech that is recorded very quietly. Every stream is
    therefore run twice in the same batch, as it is and 30 dB louder, and a
    window counts as speech when either copy says so.
    """
    import torch

    device = _vad_device
    if getattr(_vad_local, "device", None) != device:
        from silero_vad import load_silero_vad

        # One copy per reader thread: the model keeps its recurrent state inside.
        _vad_local.model = load_silero_vad().to(device)
        _vad_local.device = device
    model = _vad_local.model
    n_windows = -(-len(wav) // _VAD_WINDOW)
    n_streams = -(-n_windows // _VAD_STREAM)
    steps = _VAD_WARMUP + min(_VAD_STREAM, n_windows)
    batch = np.zeros((2 * n_streams, steps * _VAD_WINDOW), dtype=np.float32)
    for row in range(n_streams):
        first = (row * _VAD_STREAM - _VAD_WARMUP) * _VAD_WINDOW
        piece = wav[max(first, 0) : first + steps * _VAD_WINDOW]
        offset = max(-first, 0)
        batch[row, offset : offset + len(piece)] = piece
    np.clip(batch[:n_streams] * _VAD_BOOST, -1.0, 1.0, out=batch[n_streams:])
    frames = torch.from_numpy(batch).to(device)
    model.reset_states()
    out = []
    with torch.no_grad():
        for step in range(steps):
            out.append(model(frames[:, step * _VAD_WINDOW : (step + 1) * _VAD_WINDOW], SAMPLE_RATE))
    probs = torch.cat(out, dim=1)[:, _VAD_WARMUP:]
    probs = torch.maximum(probs[:n_streams], probs[n_streams:])
    return probs.reshape(-1).cpu().numpy()[:n_windows]


def _runs(active: np.ndarray, hop: int, min_silence: int, min_speech: int) -> list[tuple[int, int]]:
    """Turn a per-window speech mask into (start, end) sample ranges."""
    edges = np.flatnonzero(np.diff(np.concatenate(([0], active.astype(np.int8), [0]))))
    regions: list[list[int]] = []
    for start, end in zip(edges[::2] * hop, edges[1::2] * hop):
        if regions and start - regions[-1][1] < min_silence:
            regions[-1][1] = int(end)
        else:
            regions.append([int(start), int(end)])
    return [(a, b) for a, b in regions if b - a >= min_speech]


def speech_regions(wav: np.ndarray, vad: str = "silero") -> list[tuple[int, int]]:
    """Sample ranges of ``wav`` that hold speech.

    ``silero`` uses the Silero voice-activity model, which also rejects music
    and noise that carry no voice. ``energy`` only rejects stretches that are
    at least 45 dB quieter than the loud parts of the recording, so it keeps
    music and singing. Pauses shorter than 0.3 s stay inside a region.
    """
    if vad == "silero":
        probs = _silero_probabilities(wav)
        # Hysteresis: speech starts at 0.5 and lasts until the probability falls below 0.35.
        active = np.zeros(len(probs), dtype=bool)
        state = False
        for i, prob in enumerate(probs):
            state = prob >= (0.35 if state else 0.5)
            active[i] = state
        hop = _VAD_WINDOW
    elif vad == "energy":
        level = 20.0 * np.log10(_frame_energy(wav, 1) + 1e-10)
        if len(level) == 0:
            return []
        threshold = max(float(np.percentile(level, 95)) - 45.0, -70.0)
        active = level > threshold
        hop = _FRAME
    else:
        raise ValueError(f"Unknown vad {vad!r}. Use silero, energy, or none.")
    return _runs(active, hop, int(0.3 * SAMPLE_RATE), int(0.1 * SAMPLE_RATE))


def speech_islands(
    wav: np.ndarray, vad: str = "silero", min_remove_sec: float = 2.0, collar_sec: float = 0.75
) -> list[tuple[int, int]]:
    """Stretches of continuous audio that remain once the long silences are out.

    Only a silence of at least ``min_remove_sec`` is removed, and
    ``collar_sec`` of it is kept on each side. The collar protects quiet word
    onsets that the detector marks late, and shorter pauses are left alone
    because they are part of normal speech.
    """
    collar = int(collar_sec * SAMPLE_RATE)
    min_remove = int(min_remove_sec * SAMPLE_RATE)
    islands: list[list[int]] = []
    for start, end in speech_regions(wav, vad):
        if islands and start - islands[-1][1] < min_remove:
            islands[-1][1] = end
        else:
            islands.append([start, end])
    return [(max(a - collar, 0), min(b + collar, len(wav))) for a, b in islands]


def chunk_file(
    wav: np.ndarray,
    file_index: int,
    max_sec: float,
    search_sec: float,
    vad: str = "silero",
    whole_sec: float = 30.0,
    bridge_sec: float = 0.0,
    silence_db: float | None = -60.0,
) -> list[Chunk]:
    """Cut one recording into chunks of at most ``max_sec`` seconds.

    A recording of up to ``whole_sec`` seconds is returned whole, as the
    original scripts decode it, unless it never rises above ``silence_db``
    (dB relative to full scale), which means it is empty. A longer recording
    goes through voice-activity detection:

    - Silences of two seconds or more are taken out.
    - Each remaining stretch is cut at its quietest points into about equal
      pieces of at most ``max_sec`` seconds.
    - A chunk may continue across a removed silence shorter than
      ``bridge_sec`` while it stays within ``max_sec``. 0 ends the chunk at
      every removed silence.

    ``vad="none"`` skips detection and only cuts at the quietest points.
    """
    if len(wav) < _FRAME:
        return []
    floor = None if silence_db is None else 10.0 ** (silence_db / 20.0)

    def audible(a: int, b: int) -> bool:
        return b - a >= _FRAME and (floor is None or float(_frame_energy(wav[a:b], 1).max(initial=0.0)) >= floor)

    if len(wav) <= int(whole_sec * SAMPLE_RATE):
        return [Chunk(file_index, 0.0, len(wav) / SAMPLE_RATE, wav)] if audible(0, len(wav)) else []
    if vad == "none":
        cuts = cut_points(wav, max_sec, search_sec)
        return [
            Chunk(file_index, a / SAMPLE_RATE, b / SAMPLE_RATE, wav[a:b])
            for a, b in zip(cuts[:-1], cuts[1:])
            if audible(a, b)
        ]

    max_len = int(max_sec * SAMPLE_RATE)
    bridge = int(bridge_sec * SAMPLE_RATE)
    chunks: list[Chunk] = []
    group: list[tuple[int, int]] = []
    length = 0

    def flush():
        if group:
            audio = wav[group[0][0] : group[0][1]] if len(group) == 1 else np.concatenate([wav[a:b] for a, b in group])
            chunks.append(Chunk(file_index, group[0][0] / SAMPLE_RATE, group[-1][1] / SAMPLE_RATE, audio))

    for island_start, island_end in speech_islands(wav, vad):
        cuts = cut_points(wav[island_start:island_end], max_sec, search_sec)
        for number, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
            start, end = island_start + a, island_start + b
            # Only the first piece of an island follows a removed silence.
            joins = number == 0 and group and 0 < start - group[-1][1] <= bridge
            if joins and length + (end - start) <= max_len:
                group.append((start, end))
                length += end - start
            else:
                flush()
                group, length = [(start, end)], end - start
    flush()
    return chunks


def iter_chunk_groups(
    paths: list[str],
    max_sec: float,
    search_sec: float,
    group_audio_sec: float = 3600.0,
    workers: int = 8,
    silence_db: float | None = -60.0,
    vad: str = "silero",
    bridge_sec: float = 0.0,
    whole_sec: float = 30.0,
) -> Iterator[tuple[list[Chunk], dict[int, str], dict[int, float]]]:
    """Decode files on a thread pool and yield pools of chunks.

    Each pool holds about ``group_audio_sec`` seconds of audio, which bounds
    host memory on a large manifest while still giving the GPU full batches.
    Yields ``(chunks, errors, durations)``. ``errors`` maps a file index to
    the reason it could not be read. ``durations`` maps a file index to its
    length in seconds.
    """

    import queue

    workers = max(1, workers)
    done = object()
    # One pool waits while the GPU works on the previous one, so decoding and
    # inference overlap and at most three pools are in memory.
    ready: queue.Queue = queue.Queue(maxsize=1)

    def load(index: int):
        # Decoding and voice-activity detection both run here, on the pool.
        try:
            wav = read_audio(paths[index])
            pieces = chunk_file(
                wav, index, max_sec, search_sec, vad=vad, whole_sec=whole_sec, bridge_sec=bridge_sec, silence_db=silence_db
            )
            return index, len(wav) / SAMPLE_RATE, pieces, None
        except Exception as exc:  # noqa: BLE001
            return index, 0.0, None, str(exc)

    def produce():
        pool: list[Chunk] = []
        errors: dict[int, str] = {}
        durations: dict[int, float] = {}
        pooled = 0.0
        try:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                for first in range(0, len(paths), workers):
                    window = range(first, min(first + workers, len(paths)))
                    for index, seconds, pieces, error in executor.map(load, window):
                        if error is not None:
                            errors[index] = error
                            continue
                        durations[index] = seconds
                        pool.extend(pieces)
                        pooled += sum(len(c.wav) for c in pieces) / SAMPLE_RATE
                    if pooled >= group_audio_sec:
                        ready.put((pool, errors, durations))
                        pool, errors, durations, pooled = [], {}, {}, 0.0
            if pool or errors or durations:
                ready.put((pool, errors, durations))
            ready.put(done)
        except BaseException as exc:  # noqa: BLE001
            ready.put(exc)

    threading.Thread(target=produce, daemon=True).start()
    while True:
        item = ready.get()
        if item is done:
            return
        if isinstance(item, BaseException):
            raise item
        yield item


def join_chunk_texts(texts: list[str]) -> str:
    """Join the chunk transcripts of one file with single spaces."""
    return " ".join(t.strip() for t in texts if t and t.strip())


def local_snapshot(checkpoint: str, allow_patterns: list[str] | None = None) -> str:
    """Folder that holds a checkpoint, downloading it from Hugging Face only when it is not cached.

    Handing the engines a folder instead of a repo id keeps them off the
    network: a repo id costs dozens of Hub requests on every start.
    """
    if Path(checkpoint).exists():
        return str(checkpoint)
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(checkpoint, allow_patterns=allow_patterns, local_files_only=True)
    except Exception:  # noqa: BLE001
        return snapshot_download(checkpoint, allow_patterns=allow_patterns)
