from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from tensorflow import keras

from perclos_utils import CLASSES, load_image_for_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "my_test_windows" / "manifest.csv"
DEFAULT_MODEL = PROJECT_ROOT / "models" / "eye_state_mobilenetv3.keras"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Use a trained CNN to auto-label extracted PERCLOS frames.")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST), help="Path to manifest.csv from extraction.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Path to trained eye-state model.")
    parser.add_argument("--confidence", type=float, default=0.70, help="Minimum confidence needed to auto-label.")
    return parser.parse_args()


def read_rows(manifest_path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with manifest_path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        fieldnames = list(reader.fieldnames or [])

    for field in ["manual_label", "cnn_label", "cnn_confidence"]:
        if field not in fieldnames:
            fieldnames.append(field)
            for row in rows:
                row[field] = ""

    return rows, fieldnames


def write_rows(manifest_path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    with manifest_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    manifest_path = Path(args.manifest)
    model_path = Path(args.model)

    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}. Train the CNN first.")

    model = keras.models.load_model(model_path)
    rows, fieldnames = read_rows(manifest_path)

    counts = {"open": 0, "closed": 0, "uncertain": 0}
    for row in rows:
        image_path = Path(row["image_path"])
        image = np.expand_dims(load_image_for_model(image_path), axis=0)
        probabilities = model.predict(image, verbose=0)[0]
        class_index = int(np.argmax(probabilities))
        label = CLASSES[class_index]
        confidence = float(probabilities[class_index])

        row["cnn_label"] = label
        row["cnn_confidence"] = f"{confidence:.4f}"

        if confidence >= args.confidence:
            row["manual_label"] = label
            counts[label] += 1
        else:
            counts["uncertain"] += 1

    write_rows(manifest_path, rows, fieldnames)
    print(f"Updated manifest: {manifest_path}")
    print(f"CNN open: {counts['open']}")
    print(f"CNN closed: {counts['closed']}")
    print(f"Uncertain below confidence threshold: {counts['uncertain']}")
    print("Review uncertain or low-confidence labels before final reporting.")


if __name__ == "__main__":
    main()
