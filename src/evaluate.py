"""Report throughput and optional human-label accuracy on the same video IDs."""
import argparse
import collections
import json
import math
import statistics
from pathlib import Path

from semantic import PROMPTS

CLASSES = set(PROMPTS)


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def summarize(rows: list[dict], labels: list[dict] | None = None) -> dict:
    ids = [r["video_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate prediction video_id")
    valid = [r for r in rows if r.get("class") in CLASSES]
    times = [r["features"]["decode_s"] + r.get("semantic_s", 0.) for r in valid]
    report = {"n_total": len(rows), "n_success": len(valid), "n_errors": len(rows)-len(valid),
              "class_counts": dict(collections.Counter(r["class"] for r in valid)),
              "median_wall_s": statistics.median(times) if times else None,
              "p90_wall_s": sorted(times)[math.ceil(.9 * len(times))-1] if times else None,
              "total_video_hours": sum(r["features"]["duration_s"] for r in valid)/3600,
              "total_decode_wall_s": sum(times)}
    if labels is not None:
        truth = {r["video_id"]: r["class"] for r in labels}
        if len(truth) != len(labels) or any(v not in CLASSES for v in truth.values()):
            raise ValueError("Labels need unique IDs and one of the eight semantic classes")
        matched = [(r["class"], truth[r["video_id"]]) for r in valid if r["video_id"] in truth]
        report["n_labeled"] = len(matched)
        report["accuracy"] = sum(a == b for a, b in matched) / len(matched) if matched else None
        report["recall_by_class"] = {c: sum(a == c and b == c for a,b in matched)/sum(b == c for _,b in matched)
                                      for c in sorted(CLASSES) if any(b == c for _,b in matched)}
        report["macro_recall"] = statistics.mean(report["recall_by_class"].values()) if matched else None
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--labels", type=Path, help="Optional independent human labels JSONL")
    args = parser.parse_args()
    print(json.dumps(summarize(read_jsonl(args.predictions),
                               read_jsonl(args.labels) if args.labels else None), indent=2))


if __name__ == "__main__":
    main()
