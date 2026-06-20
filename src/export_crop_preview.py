from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2

from perclos_utils import center_eye_region


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "models" / "crop_preview"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export sample crops from a video to verify the eye region.")
    parser.add_argument("--video", required=True, help="Path to input video.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output folder for crop preview images.")
    parser.add_argument("--sample-rate", type=float, default=1.0, help="Frames per second to sample.")
    parser.add_argument("--max-images", type=int, default=80, help="Maximum number of preview images to save.")
    parser.add_argument("--crop-x1", type=float, default=0.20, help="Left crop boundary as a ratio of frame width.")
    parser.add_argument("--crop-y1", type=float, default=0.20, help="Top crop boundary as a ratio of frame height.")
    parser.add_argument("--crop-x2", type=float, default=0.80, help="Right crop boundary as a ratio of frame width.")
    parser.add_argument("--crop-y2", type=float, default=0.55, help="Bottom crop boundary as a ratio of frame height.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    video_path = Path(args.video)
    output_dir = Path(args.output)

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    # this opens the video using OPenCV
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    # Get the video frames 
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    #THis calculates how many frames to skip between saved crops
    sample_every_frames = max(1, round(fps / args.sample_rate))
    output_dir.mkdir(parents=True, exist_ok=True)

    frame_index = 0
    saved_count = 0
    rows: list[dict[str, str | int | float]] = []
    # this loop keeps reading frames until the script has saved enought images
    while saved_count < args.max_images:
        ok, frame = cap.read()
        # this reads one frame from the vidoe
        # ok tells whether reading suceeded 

        if not ok:
            break
            # this telling us we only go through some of the video
        if frame_index % sample_every_frames == 0:
            timestamp_sec = frame_index / fps
            crop = center_eye_region(
                frame,
                args.crop_x1,
                args.crop_y1,
                args.crop_x2,
                args.crop_y2,
            )
            image_path = output_dir / f"crop_{saved_count + 1:03d}_{timestamp_sec:.2f}s.png"
            cv2.imwrite(str(image_path), crop)
            rows.append(
                {
                    "index": saved_count + 1,
                    "timestamp_sec": round(timestamp_sec, 2),
                    "frame_index": frame_index,
                    "image_path": str(image_path),
                }
            )
            saved_count += 1

        frame_index += 1

    cap.release()

    csv_path = output_dir / "crop_preview.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["index", "timestamp_sec", "frame_index", "image_path"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {saved_count} crop preview images to {output_dir}")
    print(f"Crop ratios: x1={args.crop_x1}, y1={args.crop_y1}, x2={args.crop_x2}, y2={args.crop_y2}")


if __name__ == "__main__":
    main()
