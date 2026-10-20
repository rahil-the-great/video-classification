"""Classify a directory of local VideoMME sample videos into chunking routes."""
import argparse
import json
import sys
from pathlib import Path
from classifier import classify
from semantic import SemanticModel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, required=True, help="Directory of .mp4 files")
    parser.add_argument("--output", type=Path, default=Path("results/predictions.jsonl"))
    parser.add_argument("--limit", type=int, default=None, help="Limit for smoke tests")
    parser.add_argument("--model-dir", type=Path, default=Path("data/model"))
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    paths = sorted(args.videos.glob("*.mp4"))
    if not paths:
        parser.error(f"No .mp4 files in {args.videos}; run src/download.py first")
    model = SemanticModel(args.model_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    errors = 0
    with args.output.open("w") as out:
        for path in paths[:args.limit]:
            try:
                record = classify(path, model)
            except (OSError, RuntimeError, ValueError) as exc:
                record = {"video_id": path.stem, "error": str(exc)}
                errors += 1
            out.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)
    if errors:
        print(f"{errors} video(s) failed; see {args.output}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
