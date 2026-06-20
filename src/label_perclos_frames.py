from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "perclos_windows_full_test" / "manifest.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Manually label extracted PERCLOS frames as open or closed.")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST), help="Path to manifest.csv from extraction.")
    parser.add_argument("--start-row", type=int, default=0, help="Start labeling at this row number.")
    parser.add_argument(
        "--only",
        choices=["all", "unlabeled", "uncertain"],
        default="all",
        help="Choose which rows to review.",
    )
    return parser.parse_args()


def read_rows(manifest_path: Path) -> list[dict[str, str]]:
    with manifest_path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_rows(manifest_path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    with manifest_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    rows = read_rows(manifest_path)
    if not rows:
        raise RuntimeError("Manifest has no rows.")

    fieldnames = list(rows[0].keys())
    if "manual_label" not in fieldnames:
        fieldnames.append("manual_label")
        for row in rows:
            row["manual_label"] = ""

    print("Controls:")
    print("  o = label open")
    print("  c = label closed")
    print("  s = skip")
    print("  q = save and quit")

    for index in range(args.start_row, len(rows)):
        row = rows[index]
        manual_label = row.get("manual_label", "").strip().lower()
        auto_label = row.get("auto_label", "").strip().lower()

        if args.only == "unlabeled" and manual_label in {"open", "closed"}:
            continue
        if args.only == "uncertain" and auto_label != "uncertain":
            continue

        image_path = Path(row["image_path"])
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"Could not read image: {image_path}")
            continue

        label = row.get("manual_label", "")
        display = image.copy()
        title_text = (
            f"Row {index + 1}/{len(rows)} | Window {row['window']} | "
            f"{row['timestamp_sec']}s | current={label or 'unlabeled'}"
        )
        cv2.putText(
            display,
            title_text,
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow("Label PERCLOS Frames", display)

        key = cv2.waitKey(0) & 0xFF
        if key == ord("o"):
            row["manual_label"] = "open"
            print(f"{index + 1}: open")
        elif key == ord("c"):
            row["manual_label"] = "closed"
            print(f"{index + 1}: closed")
        elif key == ord("s"):
            print(f"{index + 1}: skipped")
        elif key == ord("q"):
            write_rows(manifest_path, rows, fieldnames)
            cv2.destroyAllWindows()
            print(f"Saved labels to {manifest_path}")
            return

        if (index + 1) % 20 == 0:
            write_rows(manifest_path, rows, fieldnames)

    write_rows(manifest_path, rows, fieldnames)
    cv2.destroyAllWindows()
    print(f"Finished. Saved labels to {manifest_path}")


if __name__ == "__main__":
    main()
