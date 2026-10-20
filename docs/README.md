# Technical evidence

## System

A CPU worker probes each video's duration; extracts three 3 s grayscale windows at 2 fps and 96 × 54; and calculates within-window pixel change, between-window image change, high-motion fraction, and edge density. The first three determine the visual-only baseline route. For semantic content, FFmpeg seeks to one RGB frame at each of 10%, 50%, and 90% duration. A quantized TinyCLIP ViT-8M/16 Text-3M ONNX model compares the batched images with eight fixed descriptions. Averaged similarity scores pick the content category; a mapping picks a proposed chunk strategy. This is zero-shot inference: no VideoMME answers or dataset metadata enter the model. Edge density is recorded but currently unused in routing.

The ONNX model is about 24.3 MB; the tokenizer about 3.6 MB. It is downloaded once, checksum verified, and loaded once per process. FFmpeg seeks into long videos so the frame count is bounded, although seek latency still varies with encoding and storage. Production deployment could queue uploads, cache repeated content by hash, keep a bounded CPU worker pool, store per-video scores, and monitor decode failures, model latency, route mix, and manual override rate. A downstream indexer would implement the chunk policies, including shot detection or speech alignment where needed.

## Measured smoke run (2026-10-19)

Three smallest videos from `aintropy-ai/video-mme-sample10` (about 7.95 MB total) were downloaded. All three processed: 2 `egocentric`, 1 `animation`, 0 failures. Their combined video duration is about 175.55 s. Total visual-extraction-plus-model wall time was 1.76 s, with median 0.59 s and nearest-rank p90 0.69 s on this workspace. Download and one-time model load are excluded from the per-video timing. These are smoke results, not measured accuracy or full-90 throughput. `run.yaml` executes all 90 videos (about 11.2 GB) for the full benchmark; those results have not been run here.

## How to evaluate quality

1. Have people independently label the 90 videos into the eight content classes using a written rubric, and explicitly record uncertain or multi-genre cases. Review a subset with a second annotator. The three Q&A questions per video are not three independent classification examples.
2. Report accuracy, macro recall, class confusion, and video-level uncertainty intervals. Compare against the visual-only route and a simple majority-class baseline. Do not select prompts or thresholds on the same videos later used as an unbiased test without disclosing it.
3. Report median/p90 processing latency, error rate, model/download size, and video-hours processed per CPU-hour. Measure retrieval quality of resulting chunks separately when the downstream chunker exists.
4. Audit videos where the three frames miss a short event, games resemble animation, sports resemble egocentric footage, or podcasts are visually indistinguishable from interviews. The model has no audio. Its softmax scores are relative to the eight prompts and should not be treated as calibrated certainty.

