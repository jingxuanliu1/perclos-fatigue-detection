from __future__ import annotations

"""Import the OACE Kaggle open/closed eye dataset into data/raw.

This script is only a dataset preparation step. It does not train the model by
itself. Its job is to copy OACE images into the same folder structure used by
train_eye_state_transfer.py:

data/raw/open   -> class 0
data/raw/closed -> class 1

Project flow:
OACE Kaggle archive -> this importer -> data/raw/open + data/raw/closed
-> train_eye_state_transfer.py -> models/eye_state_mobilenetv3.keras
-> realtime_perclos_demo_eyes.py.
"""

import argparse
import shutil
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = PROJECT_ROOT / "data" / "external" / "oace_open_close_eyes" / "OACE"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "raw"
SUPPORTED_TYPES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    """Read command-line options for importing the OACE dataset."""
    parser = argparse.ArgumentParser(description="Import OACE open/closed eye images into data/raw.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="Folder containing OACE/open and OACE/close.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output data/raw folder.")
    parser.add_argument("--max-open", type=int, default=20000, help="Maximum open images to copy.")
    parser.add_argument("--max-closed", type=int, default=20000, help="Maximum closed images to copy.")
    parser.add_argument("--prefix", default="oace", help="Filename prefix used in data/raw.")
    parser.add_argument("--clear-existing-oace", action="store_true", help="Remove old OACE imports before copying.")
    return parser.parse_args()


def remove_existing_imports(output_root: Path, prefix: str) -> None:
    """Delete only previous files imported by this script."""
    for label in ["open", "closed"]:
        folder = output_root / label
        if not folder.exists():
            continue
        for image_path in folder.glob(f"{prefix}_*"):
            image_path.unlink()


def copy_class_images(source_folder: Path, output_folder: Path, prefix: str, max_images: int) -> int:
    """Copy one class folder from OACE into the project's training folder."""
    output_folder.mkdir(parents=True, exist_ok=True)
    copied = 0

    for image_path in sorted(source_folder.iterdir()):
        if copied >= max_images:
            break
        if not image_path.is_file() or image_path.suffix.lower() not in SUPPORTED_TYPES:
            continue

        safe_name = image_path.name.replace(" ", "_").replace("(", "").replace(")", "")
        output_path = output_folder / f"{prefix}_{source_folder.name}_{safe_name}"
        if output_path.exists():
            continue

        shutil.copy2(image_path, output_path)
        copied += 1

    return copied


def main() -> None:
    """Copy OACE open/closed images into data/raw and print final counts."""
    args = parse_args()
    source_root = args.source
    output_root = args.output

    open_source = source_root / "open"
    closed_source = source_root / "close"
    if not open_source.exists() or not closed_source.exists():
        raise FileNotFoundError(f"Expected OACE/open and OACE/close under: {source_root}")

    if args.clear_existing_oace:
        remove_existing_imports(output_root, args.prefix)

    open_count = copy_class_images(open_source, output_root / "open", args.prefix, args.max_open)
    closed_count = copy_class_images(closed_source, output_root / "closed", args.prefix, args.max_closed)

    print(f"Imported OACE open images: {open_count}")
    print(f"Imported OACE closed images: {closed_count}")
    print(f"Output folder: {output_root}")


if __name__ == "__main__":
    main()
