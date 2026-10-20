"""Download and verify the pinned 24 MB TinyCLIP ONNX model and tokenizer."""
import argparse
import hashlib
import urllib.request
from pathlib import Path

REVISION = "9463a9c508a344c837ffefe9d724f3827bf2dc79"
BASE = f"https://huggingface.co/onnx-community/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M-ONNX/resolve/{REVISION}"
FILES = {
    "model_int8.onnx": ("onnx/model_int8.onnx", "844d1a46ab18acf50c989e541b12fe3b6dc7f8d6004725b4e992d142788e0600"),
    "tokenizer.json": ("tokenizer.json", "6d9109cc838977f3ca94a379eec36aecc7c807e1785cd729660ca2fc0171fb35"),
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as inp:
        while block := inp.read(1024 * 1024):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/model"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, (remote, expected) in FILES.items():
        dest = args.output / name
        if dest.is_file() and digest(dest) == expected:
            print(f"cached {dest}")
            continue
        tmp = dest.with_suffix(dest.suffix + ".part")
        try:
            with urllib.request.urlopen(f"{BASE}/{remote}?download=true", timeout=120) as response, tmp.open("wb") as out:
                while block := response.read(1024 * 1024):
                    out.write(block)
            if digest(tmp) != expected:
                raise RuntimeError(f"SHA-256 mismatch: {name}")
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)
        print(f"downloaded {dest}")


if __name__ == "__main__":
    main()
