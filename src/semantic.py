"""CPU zero-shot video content classifier using quantized TinyCLIP ONNX."""
from __future__ import annotations

import subprocess
import time
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

MODEL_ID = "onnx-community/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M-ONNX"
# One prompt per class keeps inference and text encoding inexpensive. These are
# candidates, not a complete ontology; scores depend on this prompt set.
PROMPTS = {
    "gameplay": "a screenshot of someone playing a video game",
    "sports": "a video of people playing a sport",
    "wildlife": "a nature documentary showing wild animals",
    "talking_head": "a person speaking to a camera in an interview or podcast",
    "presentation": "a lecture showing slides, diagrams, or a screen",
    "egocentric": "a first person view from a moving camera",
    "animation": "an animated cartoon or illustrated video",
    "other": "a live action video of an everyday activity",
}
MEAN = np.array([.48145466, .4578275, .40821073], dtype=np.float32)
STD = np.array([.26862954, .26130258, .27577711], dtype=np.float32)


def frame(path: Path, at: float) -> np.ndarray:
    """Decode one center-cropped RGB image and apply CLIP normalization."""
    result = subprocess.run([
        imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-ss", f"{at:.3f}",
        "-i", str(path), "-frames:v", "1", "-vf",
        "scale=224:224:force_original_aspect_ratio=increase,crop=224:224,format=rgb24",
        "-an", "-sn", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=90)
    if result.returncode or len(result.stdout) != 224 * 224 * 3:
        raise RuntimeError(f"Could not decode RGB frame at {at:.2f}s: {path}: "
                           f"{result.stderr.decode(errors='replace')[-300:]}")
    rgb = np.frombuffer(result.stdout, np.uint8).reshape(224, 224, 3).astype(np.float32) / 255.
    return ((rgb - MEAN) / STD).transpose(2, 0, 1)


class SemanticModel:
    """Load weights once, then batch three images per video on the CPU."""

    def __init__(self, model_dir: Path):
        model_file = model_dir / "model_int8.onnx"
        tokenizer_file = model_dir / "tokenizer.json"
        if not model_file.is_file() or not tokenizer_file.is_file():
            raise FileNotFoundError("Model files missing; run python src/download_model.py")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(model_file), options, providers=["CPUExecutionProvider"])
        tokenizer = Tokenizer.from_file(str(tokenizer_file))
        tokenizer.enable_truncation(max_length=77)
        tokenizer.enable_padding(length=77, pad_id=49407, pad_token="<|endoftext|>")
        encoded = tokenizer.encode_batch(list(PROMPTS.values()))
        self.text = {
            "input_ids": np.array([item.ids for item in encoded], dtype=np.int64),
            "attention_mask": np.array([item.attention_mask for item in encoded], dtype=np.int64),
        }

    def predict(self, path: Path, duration_s: float) -> dict:
        start = time.perf_counter()
        timestamps = [max(0., min(duration_s - .05, duration_s * fraction))
                      for fraction in (.1, .5, .9)]
        pixels = np.stack([frame(path, at) for at in timestamps])
        # Similarities are relative to this exact set of descriptions. Average
        # logits across frames, then softmax across candidate classes.
        logits = self.session.run(["logits_per_image"],
                                  {**self.text, "pixel_values": pixels})[0].mean(axis=0)
        probabilities = np.exp(logits - np.max(logits))
        probabilities /= probabilities.sum()
        scores = {label: float(probabilities[i]) for i, label in enumerate(PROMPTS)}
        return {"class": max(scores, key=scores.get), "scores": scores,
                "semantic_s": time.perf_counter() - start}
