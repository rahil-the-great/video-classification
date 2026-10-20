"""Bounded visual feature extraction and interpretable chunking-route classifier."""
from __future__ import annotations

import math
import re
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import imageio_ffmpeg

WIDTH, HEIGHT = 96, 54
FPS = 2
WINDOW_SECONDS = 3
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


@dataclass(frozen=True)
class Features:
    duration_s: float
    within_change: float
    window_change: float
    high_motion_fraction: float
    edge_density: float
    samples: int
    decode_s: float


def _run(command: list[str], timeout: int = 90) -> bytes:
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            timeout=timeout, check=False)
    if result.returncode:
        raise RuntimeError(f"{command[0]} failed: {result.stderr.decode(errors='replace')[-500:]}")
    return result.stdout


def probe(path: Path) -> float:
    result = subprocess.run([FFMPEG, "-hide_banner", "-i", str(path)],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
    match = re.search(rb"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", result.stderr)
    if not match:
        raise ValueError(f"Could not read video duration: {path}")
    hours, minutes, seconds = match.groups()
    duration = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"Invalid duration: {path}")
    return duration


def _window(path: Path, start: float, length: float) -> np.ndarray:
    # Input-side seek bounds decoding on long videos. fps applies after seeking.
    raw = _run([FFMPEG, "-nostdin", "-v", "error", "-ss", f"{start:.3f}",
                "-i", str(path), "-t", f"{length:.3f}",
                "-vf", f"fps={FPS},scale={WIDTH}:{HEIGHT}:flags=fast_bilinear,format=gray",
                "-an", "-sn", "-f", "rawvideo", "-pix_fmt", "gray", "-"], timeout=90)
    frame_bytes = WIDTH * HEIGHT
    n = len(raw) // frame_bytes
    if n == 0:
        return np.empty((0, HEIGHT, WIDTH), dtype=np.uint8)
    return np.frombuffer(raw[:n * frame_bytes], dtype=np.uint8).reshape(n, HEIGHT, WIDTH)


def extract(path: Path) -> Features:
    started = time.perf_counter()
    duration = probe(path)
    length = min(WINDOW_SECONDS, duration)
    max_start = max(0., duration - length)
    starts = sorted({round(max_start * fraction, 3) for fraction in (0.1, 0.5, 0.9)})
    windows = [_window(path, start, length) for start in starts]
    windows = [w for w in windows if len(w)]
    if not windows:
        raise ValueError(f"No decoded video frames: {path}")
    # Luma difference is scale independent and requires no pretrained weights.
    changes = [np.abs(w[1:].astype(np.int16) - w[:-1].astype(np.int16)).mean(axis=(1, 2)) / 255.
               for w in windows if len(w) > 1]
    changes = np.concatenate(changes) if changes else np.array([0.])
    # Compare window means; sampled windows represent the full timeline.
    means = [np.mean(w.astype(np.float32), axis=0) for w in windows]
    between = [np.abs(a - b).mean() / 255. for a, b in zip(means, means[1:])]
    all_frames = np.concatenate(windows)
    horizontal = np.abs(np.diff(all_frames.astype(np.int16), axis=2))
    vertical = np.abs(np.diff(all_frames.astype(np.int16), axis=1))
    edge = (float((horizontal > 35).mean()) + float((vertical > 35).mean())) / 2
    return Features(duration, float(np.median(changes)),
                    float(np.median(between)) if between else 0.,
                    float((changes > 0.09).mean()), edge,
                    len(all_frames), time.perf_counter() - started)


def route(f: Features) -> tuple[str, str]:
    """Return a visual behavior and its proposed index chunking rule."""
    if f.within_change < 0.025 and f.window_change < 0.075:
        return "stable", "sample_30s_with_change_triggers"
    if f.within_change < 0.045 and f.window_change >= 0.075:
        return "edited", "segment_at_shot_boundaries"
    if f.within_change >= 0.09 or f.high_motion_fraction >= 0.5:
        return "active", "short_overlapping_4s_chunks"
    return "mixed", "adaptive_10s_chunks"


SEMANTIC_STRATEGY = {
    "gameplay": "short_overlapping_4s_chunks",
    "sports": "short_overlapping_4s_chunks",
    "wildlife": "adaptive_8s_with_change_triggers",
    "talking_head": "speech_aligned_20s_chunks",
    "presentation": "slide_change_or_30s_chunks",
    "egocentric": "short_overlapping_6s_chunks",
    "animation": "segment_at_shot_boundaries",
}


def classify(path: Path, model) -> dict:
    f = extract(path)
    visual_label, fallback_strategy = route(f)
    semantic = model.predict(path, f.duration_s)
    label = semantic["class"]
    return {"video_id": path.stem, "class": label, "visual_class": visual_label,
            "chunk_strategy": SEMANTIC_STRATEGY.get(label, fallback_strategy),
            "semantic_scores": semantic["scores"], "model": "TinyCLIP-ViT-8M-16-Text-3M int8",
            "features": asdict(f), "semantic_s": semantic["semantic_s"]}
