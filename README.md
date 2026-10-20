# Video classifier for chunk routing (Problem 1.1)

The pipeline combines a small pretrained image-text model with bounded visual-change measurements. Quantized TinyCLIP scores sampled frames against eight content descriptions (gameplay, sports, wildlife, talking head, presentation, egocentric, animation, other). The winning category selects a proposed chunking policy. The separate visual-change route is retained for diagnostics and the `other` fallback. This is video-level routing, not a video chunker.

## Reproduce

Requirements: Python 3.10+, network access to PyPI and Hugging Face, and about 11.2 GB free for the complete video sample. The setup installs CPU ONNX Runtime and an FFmpeg binary through Python packages.

```bash
pip install -r requirements.txt
python src/download_model.py
python src/download.py --limit 3
python src/main.py --videos data/videos --output results/predictions.jsonl
python src/evaluate.py --predictions results/predictions.jsonl
python -m unittest discover -s tests -v
```

For the complete prescribed 10% VideoMME sample, omit `--limit 3` when downloading. The exact full-sample commands are in `run.yaml` and run all 90 videos. The downloader checks expected video byte sizes and writes atomically. Model weights (24.3 MB) and tokenizer (3.6 MB) are pinned to a Hugging Face revision and verified by SHA-256. Weights and data are not committed.

## What is computed

Three 3 s grayscale windows (2 fps, 96 × 54) estimate local motion and differences across the timeline. Three additional 224 × 224 RGB frames, one near 10%, 50%, and 90% duration, are batched through an INT8 TinyCLIP ONNX model. The model compares each frame with eight fixed text prompts; logits are averaged across frames and normalized across the eight candidates. These scores are relative to this prompt set, not calibrated probabilities. No QA answer, subtitle, domain, filename, or duration category is used to predict content.

| Content class | Suggested downstream policy |
|---|---|
| gameplay, sports | 4 s overlapping chunks for short actions |
| wildlife | 8 s adaptive chunks with visual change triggers |
| talking head | 20 s chunks aligned to speech, once speech timing is available |
| presentation | Slide changes or 30 s chunks |
| egocentric | 6 s overlapping chunks |
| animation | Shot boundaries |
| other | Visual-change baseline: stable, edited, active, or mixed |

These policies are hypotheses for an indexer; actual chunk detection and audio alignment are not implemented. The visual baseline's hand-set thresholds are in `src/classifier.py`.

## Evaluation

`src/evaluate.py` reports successful/failed videos, class counts, median and p90 per-video processing wall time (visual extraction plus semantic inference), and total video duration. Supply independently annotated JSONL via `--labels labels.jsonl` for accuracy, per-class recall, and macro recall. Each line is `{"video_id":"<file stem>","class":"sports"}` using one of the eight semantic classes. The VideoMME Q&A answers are not ground truth for this classification task. Label all 90 before reporting accuracy, and compare this model against the visual-only baseline. See `docs/README.md` for measured smoke results and limitations.

