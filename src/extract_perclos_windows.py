from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2

from perclos_utils import center_eye_region


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = PROJECT_ROOT / "data" / "perclos_windows"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract video frames grouped by PERCLOS time windows.")
    parser.add_argument("--video", required=True, help="Path to input driver video.")
    parser.add_argument("--output", default=str(OUTPUT_ROOT), help="Output folder for windowed frame samples.")
    parser.add_argument("--window-sec", type=float, default=30.0, help="Length of each PERCLOS window in seconds.")
    parser.add_argument("--sample-rate", type=float, default=1.0, help="How many frames to save per second.")
    parser.add_argument("--max-sec", type=float, default=0.0, help="Optional maximum seconds to process for a quick test.")
    parser.add_argument("--full-frame", action="store_true", help="Save full frame instead of center eye-region crop.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    video_path = Path(args.video)
    output_root = Path(args.output)

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    #video_path take the video path and open the video file
    #  using OpenCV's VideoCapture class.
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    # extract the video's frames per second (FPS) and 
    # total frame count to calculate the duration
    #  of the video in seconds.
    # you can change to 60 if you want to sample more frames, but it will take more time to process
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    # counting the total number of frame in this video
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = frame_count / fps if fps else 0.0
    sample_every_frames = max(1, round(fps / args.sample_rate))
    #This creates the output folder if it does not already exist, and prepares a manifest CSV file to store metadata about the saved frames.
    output_root.mkdir(parents=True, exist_ok=True)
    #create a path for csv file
    manifest_path = output_root / "manifest.csv"
    # This start counter for how many frames are savedd
    saved_count = 0
    # This tracks the current frame number in the video
    frame_index = 0
    rows: list[dict[str, str | int | float]] = []

    while True:
        # this reads the next frame from the video. 
        # If there are no more frames to read, 
        # it breaks the loop.
        ok, frame = cap.read()
        if not ok:
            break
        # the timestamp of the current frame in seconds 
        # is calculated
        timestamp_sec = frame_index / fps
        if args.max_sec > 0 and timestamp_sec >= args.max_sec:
            break

        if frame_index % sample_every_frames == 0:
            #calculate the window index based on the timestamp
            #  and the specified window length in seconds.
            window_index = int(timestamp_sec // args.window_sec) + 1
            #this calculates the start time of the current window
            window_start = (window_index - 1) * args.window_sec
            window_end = window_index * args.window_sec
            #this creates the folder name for the current time window
            window_dir = output_root / f"window_{window_index:03d}_{int(window_start)}s_{int(window_end)}s"
            #this creates the time_window folder if ir does not already exists
            window_dir.mkdir(parents=True, exist_ok=True)
            #this decides what image to save
            image = frame if args.full_frame else center_eye_region(frame)
            #this create a image file name
            image_name = f"frame_{frame_index:06d}_{timestamp_sec:.2f}s.png"
            # this creates a path
            image_path = window_dir / image_name
            cv2.imwrite(str(image_path), image)

            rows.append(
                {
                    "window": window_index,
                    "window_start_sec": round(window_start, 2),
                    "window_end_sec": round(window_end, 2),
                    "frame_index": frame_index,
                    "timestamp_sec": round(timestamp_sec, 2),
                    "image_path": str(image_path),
                    "manual_label": "",
                }
            )
            saved_count += 1

        frame_index += 1

    cap.release()

    with manifest_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "window",
                "window_start_sec",
                "window_end_sec",
                "frame_index",
                "timestamp_sec",
                "image_path",
                "manual_label",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Video FPS: {fps:.2f}")
    print(f"Video duration: {duration_sec:.2f} seconds")
    print(f"Saved {saved_count} sampled frames to {output_root}")
    print(f"Saved manifest to {manifest_path}")
    print("Next: label frames as open or closed, then train the CNN model.")


if __name__ == "__main__":
    main()
