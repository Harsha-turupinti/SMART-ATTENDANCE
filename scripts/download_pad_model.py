"""Download MiniFASNet V2 ONNX anti-spoofing model.

Downloads the pretrained MiniFASNet V2 ONNX model from a community
source and places it in the models/anti_spoof/ directory.

Usage:
    python scripts/download_pad_model.py
    python scripts/download_pad_model.py --output models/anti_spoof
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

# Known model URLs (community ONNX exports)
_MODEL_URLS = [
    (
        "https://huggingface.co/garciafido/minifasnet-v2-anti-spoofing-onnx/resolve/main/minifasnet_v2.onnx",
        "minifasnet_v2.onnx",
        "d7b3cd9ba8a7ceb13baa8c4720902e27ca3112eff52f926c08804af6b6eecc7b",
    ),
]


def download_model(output_dir: str = "models/anti_spoof") -> bool:
    """Download MiniFASNet V2 ONNX model.

    Args:
        output_dir: Target directory for the model file.

    Returns:
        True if download succeeded, False otherwise.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    for url, filename, expected_hash in _MODEL_URLS:
        target = output_path / filename
        if target.exists():
            file_hash = hashlib.sha256(target.read_bytes()).hexdigest()
            if not expected_hash or file_hash == expected_hash:
                print(f"Model already exists and verified: {target}")
                return True
            print(f"Model exists but hash mismatch. Re-downloading...")

        print(f"Downloading {filename} from {url}...")
        try:
            urllib.request.urlretrieve(url, str(target))
            file_hash = hashlib.sha256(target.read_bytes()).hexdigest()
            if expected_hash and file_hash != expected_hash:
                print(f"Checksum mismatch: expected {expected_hash}, got {file_hash}", file=sys.stderr)
                target.unlink()
                continue
            size_mb = target.stat().st_size / (1024 * 1024)
            print(f"Downloaded and verified: {target} ({size_mb:.2f} MB)")
            return True
        except Exception as exc:
            print(f"Download failed from {url}: {exc}", file=sys.stderr)
            if target.exists():
                target.unlink()
            continue

    print(
        "Failed to download model. Please manually download from:\n"
        "  https://huggingface.co/garciafido/minifasnet-v2-anti-spoofing-onnx\n"
        f"and place the .onnx file in {output_path}/",
        file=sys.stderr,
    )
    return False


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download MiniFASNet V2 ONNX anti-spoofing model"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="models/anti_spoof",
        help="Target directory for model files",
    )
    args = parser.parse_args()

    success = download_model(args.output)
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
