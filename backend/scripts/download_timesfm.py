#!/usr/bin/env python3
"""Download the Google TimesFM 3.0 PyTorch checkpoint from Hugging Face."""

import argparse
import os
import sys
from pathlib import Path


def positive_int(value: str) -> int:
    try:
        count = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected an integer") from exc
    if count < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return count


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-id",
        default="google/timesfm-3.0-pytorch",
        help="Hugging Face model repository (default: %(default)s)",
    )
    parser.add_argument(
        "--revision",
        default="main",
        help="Repository revision, branch, tag, or commit (default: %(default)s)",
    )
    parser.add_argument(
        "--destination",
        type=Path,
        default=project_root / "models" / "google--timesfm-3.0-pytorch",
        help="Checkpoint destination directory",
    )
    parser.add_argument(
        "--max-workers",
        type=positive_int,
        default=8,
        help="Parallel download worker count (default: %(default)s)",
    )
    parser.add_argument(
        "--token",
        default=os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN"),
        help="Hugging Face token (defaults to HF_TOKEN or HUGGING_FACE_HUB_TOKEN)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print(
            "Missing dependency: huggingface-hub. "
            "Install it with 'python -m pip install huggingface-hub'.",
            file=sys.stderr,
        )
        return 1

    args.destination = args.destination.expanduser().resolve()
    args.destination.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {args.repo_id} ({args.revision})")
    print(f"Destination: {args.destination}")

    try:
        downloaded_path = snapshot_download(
            repo_id=args.repo_id,
            revision=args.revision,
            local_dir=args.destination,
            local_dir_use_symlinks=False,
            token=args.token,
            max_workers=args.max_workers,
        )
    except Exception as exc:
        print(f"Download failed: {exc}", file=sys.stderr)
        return 1

    checkpoint = Path(downloaded_path)
    config = checkpoint / "config.json"
    weights = list(checkpoint.glob("*.safetensors"))

    if not config.is_file():
        print(f"Download completed but config.json is missing from {checkpoint}", file=sys.stderr)
        return 1
    if not weights:
        print(f"Download completed but no .safetensors files found in {checkpoint}", file=sys.stderr)
        return 1

    print("Download complete.")
    print(f"Checkpoint: {checkpoint}")
    print("Weights:")
    for weight in sorted(weights):
        print(f"  - {weight.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
