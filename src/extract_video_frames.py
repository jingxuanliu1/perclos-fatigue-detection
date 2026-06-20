from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from perclos_utils import center_eye_region


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = PROJECT_ROOT / "data" / "frames_to_label"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract eye-region images from a driver video for manual labeling.")
    parser.add_argument("--video", required=True, help="Path to input video.")
    parser.add_argument("--output", default=str(OUTPUT_ROOT), help="Folder for extracted frames.")
    parser.add_argument("--every", type=int, default=10, help="Save one frame every N video frames.")
    parser.add_argument("--full-frame", action="store_true", help="Save full frames instead of the center eye-region crop.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    video_path = Path(args.video)
    output_dir = Path(args.output)

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    frame_index = 0
    saved_count = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_index % args.every == 0:
            image = frame if args.full_frame else center_eye_region(frame)
            output_path = output_dir / f"frame_{frame_index:06d}.png"
            cv2.imwrite(str(output_path), image)
            saved_count += 1

        frame_index += 1

    cap.release()
    print(f"Saved {saved_count} frames to {output_dir}")
    print("Manually move useful images into data/raw/open or data/raw/closed before training.")


if __name__ == "__main__":
    main()
