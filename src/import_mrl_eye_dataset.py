from __future__ import annotations

"""Import MRL eye dataset images into this project's training folders.

This script is used only when expanding the dataset. It copies selected MRL
images into data/raw/open and data/raw/closed so the MobileNetV3 training script
can use them.

MRL filenames contain useful metadata:
subject_image_gender_glasses_eyeState_reflection_lighting_sensor.png

The most important field for labels is eyeState:
- 0 means closed
- 1 means open

For improving real webcam accuracy, the hard-case filters are useful:
- glasses == 1
- reflection != 0
- lighting == 1

Those cases better match common failure modes such as glasses glare, bright
reflections, and unusual lighting.
"""

import argparse
import shutil
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MRL_ROOT = PROJECT_ROOT / "data" / "external" / "mrl_eye_dataset" / "extracted" / "mrlEyes_2018_01"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "raw"


def parse_args() -> argparse.Namespace:
    # Command-line options let us choose dataset location and import limits.
    parser = argparse.ArgumentParser(description="Import selected MRL Eye Dataset images into open/closed training folders.")
    parser.add_argument("--mrl-root", default=str(DEFAULT_MRL_ROOT), help="Extracted MRL dataset root.")
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT), help="Training dataset root.")
    parser.add_argument("--max-open", type=int, default=3000, help="Maximum open-eye images to import.")
    parser.add_argument("--max-closed", type=int, default=3000, help="Maximum closed-eye images to import.")
    parser.add_argument("--hard-only", action="store_true", help="Import only glasses/reflection/difficult-lighting examples.")
    parser.add_argument("--require-glasses", action="store_true", help="Import only images marked as glasses=1.")
    parser.add_argument("--require-reflection", action="store_true", help="Import only images marked with reflection metadata.")
    parser.add_argument("--require-difficult-lighting", action="store_true", help="Import only images marked with lighting=1.")
    parser.add_argument("--prefix", default="mrl", help="Filename prefix for copied images.")
    return parser.parse_args()


def mrl_metadata(image_path: Path) -> dict[str, str] | None:
    """Read metadata fields from an MRL filename."""
    parts = image_path.stem.split("_")
    if len(parts) < 7:
        return None
    return {
        "subject": parts[0],
        "image_id": parts[1],
        "gender": parts[2],
        "glasses": parts[3],
        "eye_state": parts[4],
        "reflection": parts[5],
        "lighting": parts[6],
    }


def eye_state_from_name(image_path: Path) -> str | None:
    """Read MRL filename metadata and convert it into open/closed label."""
    metadata = mrl_metadata(image_path)
    if metadata is None:
        return None
    # The fifth field stores eye state: 0=closed, 1=open.
    eye_state = metadata["eye_state"]
    if eye_state == "0":
        return "closed"
    if eye_state == "1":
        return "open"
    return None


def matches_filters(image_path: Path, args: argparse.Namespace) -> bool:
    """Decide whether an MRL image matches the requested hard-case filters."""
    metadata = mrl_metadata(image_path)
    if metadata is None:
        return False

    has_glasses = metadata["glasses"] == "1"
    has_reflection = metadata["reflection"] != "0"
    difficult_lighting = metadata["lighting"] == "1"
    hard_case = has_glasses or has_reflection or difficult_lighting

    if args.hard_only and not hard_case:
        return False
    if args.require_glasses and not has_glasses:
        return False
    if args.require_reflection and not has_reflection:
        return False
    if args.require_difficult_lighting and not difficult_lighting:
        return False
    return True


def main() -> None:
    # Parse command-line settings.
    args = parse_args()
    mrl_root = Path(args.mrl_root)
    output_root = Path(args.output_root)
    if not mrl_root.exists():
        raise FileNotFoundError(f"MRL root not found: {mrl_root}")

    limits = {"open": args.max_open, "closed": args.max_closed}
    counts = {"open": 0, "closed": 0}
    for label in counts:
        # Make sure data/raw/open and data/raw/closed exist.
        (output_root / label).mkdir(parents=True, exist_ok=True)

    # Search all PNG images inside the extracted MRL dataset.
    for image_path in sorted(mrl_root.rglob("*.png")):
        label = eye_state_from_name(image_path)
        if label not in counts:
            continue
        if not matches_filters(image_path, args):
            continue
        if counts[label] >= limits[label]:
            continue

        # Prefix imported images so these images are easy to recognize later.
        destination = output_root / label / f"{args.prefix}_{image_path.name}"
        if not destination.exists():
            shutil.copy2(image_path, destination)
            counts[label] += 1

        if all(counts[label_name] >= limits[label_name] for label_name in counts):
            break

    print(f"Imported open: {counts['open']}")
    print(f"Imported closed: {counts['closed']}")
    print(f"Output root: {output_root}")


if __name__ == "__main__":
    main()
