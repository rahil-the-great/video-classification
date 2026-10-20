"""Fetch VideoMME 10% sample videos; atomic downloads, optional bounded subset."""
import argparse
import json
import urllib.request
from pathlib import Path

BASE = "https://huggingface.co/datasets/aintropy-ai/video-mme-sample10/resolve/main"


def fetch(url: str, dest: Path) -> None:
    if dest.is_file() and dest.stat().st_size:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=120) as response, tmp.open("wb") as out:
            while block := response.read(1024 * 1024):
                out.write(block)
        tmp.replace(dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/videos"))
    parser.add_argument("--limit", type=int, default=None, help="Smallest files first for a quick smoke test")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    with urllib.request.urlopen("https://huggingface.co/api/datasets/aintropy-ai/video-mme-sample10/tree/main?recursive=true", timeout=120) as response:
        entries = json.load(response)
    videos = sorted((e for e in entries if e["path"].startswith("videos/") and e["path"].endswith(".mp4")), key=lambda e: (e["size"], e["path"]))
    if len(videos) != 90:
        raise RuntimeError(f"Expected 90 sample videos, found {len(videos)}")
    for entry in videos[:args.limit]:
        dest = args.output / Path(entry["path"]).name
        if dest.is_file() and dest.stat().st_size == entry["size"]:
            print(f"cached {dest}", flush=True)
            continue
        print(f"downloading {dest} ({entry['size']} bytes)", flush=True)
        fetch(f"{BASE}/{entry['path']}?download=true", dest)
        if dest.stat().st_size != entry["size"]:
            dest.unlink()
            raise RuntimeError(f"Size mismatch for {dest}")


if __name__ == "__main__":
    main()
