from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import cv2

# this one is a later version implementation
# to help me addressing the issues that my CNN does not always prefict right 
# haha
# it reads you extracted image list from manifest.csv, 
# check each image with OpenCV to see whether 
# eyes are detected, labels images as open
# if eye are found and labels images as uncertain
#  or closed if eye are not found 
# THis address the issues some time even the eye is detecting it 
# still be label as closed
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "my_test_windows" / "manifest.csv"
DATA_ROOT = PROJECT_ROOT / "data" / "raw"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Roughly auto-label extracted frames using OpenCV eye detection.")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST), help="Path to manifest.csv from extraction.")
    parser.add_argument(
        "--missing-eye-label",
        choices=["closed", "uncertain"],
        default="uncertain",
        help="How to label frames where OpenCV cannot find open eyes.",
    )
    parser.add_argument(
        "--copy-to-dataset",
        action="store_true",
        help="Copy confident open/closed images into data/raw/open and data/raw/closed.",
    )
    return parser.parse_args()

# it used a tool that is build in VScode call haar cascade eye detector
# ok, is a little old
# it is a pre-trained OpenCV model that scans an image and sayd this 
# region look like a eye
def load_eye_detector() -> cv2.CascadeClassifier:
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_eye.xml"
    #OpenCV includes pre-trained detector files. This line finds the eye detector file
    detector = cv2.CascadeClassifier(str(cascade_path))
    # real show times. this creates the OpenCV eye detector
    if detector.empty():
        raise RuntimeError(f"Could not load OpenCV eye cascade: {cascade_path}")
    return detector

# reads the manifest.csv
def read_rows(manifest_path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with manifest_path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        fieldnames = list(reader.fieldnames or [])
    # this reads all CSV rows 
    for field in ["manual_label", "auto_label", "eye_detections"]:
        # this makesure the CSV has these columns
        if field not in fieldnames:
            fieldnames.append(field)
            for row in rows:
                row[field] = ""

    return rows, fieldnames

#this writes the updated rows back into the manifest CSV
def write_rows(manifest_path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    with manifest_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        # so after the script runs, CSV gets updated with OpenCV labels
# this function checks one image and returns how many eyes OpenCV detected
def detect_open_eyes(detector: cv2.CascadeClassifier, image_path: Path) -> int:
    image = cv2.imread(str(image_path))
    if image is None:
        return 0
    # if OpenCV cannot read it, 
    # the function return 0, meaning no eyes detected
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # OpenCV haar cascade detection usually works on gray scle so we need 
    # convert to gray scale.
    eyes = detector.detectMultiScale(
        gray,
        scaleFactor=1.08,
        minNeighbors=4,
        minSize=(18, 12),
    )
    # how many eye we see and return the number 
    return len(eyes)


def copy_labeled_image(image_path: Path, label: str, row_index: int) -> None:
    output_dir = DATA_ROOT / label
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"auto_{row_index:06d}_{image_path.name}"
    shutil.copy2(image_path, output_path)
# this copies an image into the training dataset folders.

def main() -> None:
    # this reads command-line setting and make sure CSV file exists
    args = parse_args()
    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    detector = load_eye_detector()
    # this loads the haar cascade eye detector
    rows, fieldnames = read_rows(manifest_path)
    # this loads the image list from the manifest
    # we count the number of open and closed eyes
    counts = {"open": 0, "closed": 0, "uncertain": 0}
    for index, row in enumerate(rows, start=1):
        # this goes through each row in the manifest csv files
        image_path = Path(row["image_path"])
        # this gets the image file path from the CSV row
        eye_count = detect_open_eyes(detector, image_path)
        #This calls OpenCV to detect eyes.
        if eye_count > 0:
            label = "open"
        else:
            label = args.missing_eye_label
        # if the eye is find then label them as open 
        # any this that is greater then 0 like 1 or 2 then label as yes
        row["auto_label"] = label
        row["eye_detections"] = str(eye_count)
        # this updates the CSV row
        if not row.get("manual_label"):
            row["manual_label"] = label if label in {"open", "closed"} else ""
        # if no manual label is present, use the auto-detected 
        # label
        counts[label] += 1

        if args.copy_to_dataset and label in {"open", "closed"}:
            copy_labeled_image(image_path, label, index)
        # basic copy the picture into the trainning folder
    write_rows(manifest_path, rows, fieldnames)

    print(f"Updated manifest: {manifest_path}")
    print(f"Auto open: {counts['open']}")
    print(f"Auto closed: {counts['closed']}")
    print(f"Uncertain: {counts['uncertain']}")
    if args.copy_to_dataset:
        print(f"Copied confident labels into {DATA_ROOT}")
    print("Important: this is a rough first pass. Review labels before using them as final results.")


if __name__ == "__main__":
    main()
