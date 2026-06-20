from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "perclos_windows_full_test" / "manifest.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "models" / "manual_perclos_results.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calculate PERCLOS from manually labeled open/closed frames.")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST), help="Path to labeled manifest.csv.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output CSV path.")
    return parser.parse_args()

# this function explain itself
def drowsiness_label(perclos: float) -> str:
    if perclos >= 0.40:
        return "severe"
    if perclos >= 0.20:
        return "moderate"
    return "minor"


def main() -> None:
    args = parse_args()
    manifest_path = Path(args.manifest)
    output_path = Path(args.output)
    # check if the manifest file exists or not 
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    windows: dict[str, list[dict[str, str]]] = defaultdict(list)
    with manifest_path.open("r", newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            label = row.get("manual_label", "").strip().lower()
            if label in {"open", "closed"}:
                windows[row["window"]].append(row)

    if not windows:
        raise RuntimeError("No labeled rows found. Use label_perclos_frames.py first.")

    results = []
    for window in sorted(windows, key=lambda value: int(value)):
        rows = windows[window]
        closed_count = sum(row["manual_label"].strip().lower() == "closed" for row in rows)
        total_count = len(rows)
        perclos = closed_count / total_count if total_count else 0.0
        first = rows[0]
        results.append(
            {
                "window": window,
                "start_sec": first["window_start_sec"],
                "end_sec": first["window_end_sec"],
                "labeled_frames": total_count,
                "closed_frames": closed_count,
                "open_frames": total_count - closed_count,
                "perclos": round(perclos, 4),
                "perclos_percent": round(perclos * 100, 2),
                "drowsiness": drowsiness_label(perclos),
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "window",
                "start_sec",
                "end_sec",
                "labeled_frames",
                "closed_frames",
                "open_frames",
                "perclos",
                "perclos_percent",
                "drowsiness",
            ],
        )
        writer.writeheader()
        writer.writerows(results)

    print(f"Saved PERCLOS percentages to {output_path}")
    for row in results:
        print(
            f"Window {row['window']} ({row['start_sec']}-{row['end_sec']}s): "
            f"{row['closed_frames']}/{row['labeled_frames']} closed = "
            f"{row['perclos_percent']}% PERCLOS, {row['drowsiness']}"
        )


if __name__ == "__main__":
    main()
