from __future__ import annotations

import argparse
import shutil
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = PROJECT_ROOT.parents[0] / "eye_images"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "raw"

CLOSED_FOLDERS = {"close_eye", "close_eye2"}
OPEN_FOLDERS = {"front_eye", "left_eye", "right_eye", "up_eye"}
SUPPORTED_TYPES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

# define a function and return a command line argument parser 
# that can be used to specify the source 
# and output folders for importing the eye images dataset. 
# The parser also includes an option to clear existing
#  imported images before copying new ones.
def parse_args() -> argparse.Namespace:
    # This creates a command_line argument parser 
    # with a description of the script's purpose.
    parser = argparse.ArgumentParser(description="Import eye_images dataset into open/closed CNN training folders.")
    # The previous command create a line describing 
    # the script's purpose, 
    # and the next three lines add arguments to the parser.
    # The parser defines three arguments:
    parser.add_argument("--source", default=str(DEFAULT_SOURCE), help="Source eye_images folder.")
    
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output data/raw folder.")
    parser.add_argument("--clear", action="store_true", help="Clear existing imported images before copying.")
    return parser.parse_args()


def label_for_folder(folder_name: str) -> str | None:
    if folder_name in CLOSED_FOLDERS:
        return "closed"
    if folder_name in OPEN_FOLDERS:
        return "open"
    return None


def main() -> None:
    args = parse_args()
    source_root = Path(args.source)
    output_root = Path(args.output)

    if not source_root.exists():
        raise FileNotFoundError(f"Source folder not found: {source_root}")
    #clearning function
    # if the user use the tap clear in the terminall, it should be clean out
    if args.clear:
        for label in ["open", "closed"]:
            folder = output_root / label
            if folder.exists():
                for path in folder.glob("imported_*"):
                    path.unlink()

    counts = {"open": 0, "closed": 0, "skipped": 0}
    # looks inside the source dataset folder and loops through each subfolder
    for source_folder in sorted(path for path in source_root.iterdir() if path.is_dir()):
        label = label_for_folder(source_folder.name)
        # if the folder name does not match 
        # any of the expected labels (open or closed),
        if label is None:
            counts["skipped"] += len([path for path in source_folder.iterdir() if path.is_file()])
            continue
        #create output folder
        output_dir = output_root / label
        #This creates the output folder if it does not already exist
        output_dir.mkdir(parents=True, exist_ok=True)
        #loop through image files in the source folder, 
        # and for each image file, it checks if the file 
        # type is supported.
        for image_path in sorted(path for path in source_folder.iterdir() if path.is_file()):
            if image_path.suffix.lower() not in SUPPORTED_TYPES:
                counts["skipped"] += 1
                continue

            safe_name = image_path.name.replace(" ", "_").replace("(", "").replace(")", "")
            output_path = output_dir / f"imported_{source_folder.name}_{safe_name}"
            shutil.copy2(image_path, output_path)
            counts[label] += 1

    print(f"Imported open images: {counts['open']}")
    print(f"Imported closed images: {counts['closed']}")
    print(f"Skipped files: {counts['skipped']}")
    print(f"Output folder: {output_root}")


if __name__ == "__main__":
    main()
