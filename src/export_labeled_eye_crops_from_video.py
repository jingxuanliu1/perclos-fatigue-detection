from __future__ import annotations

"""Export labeled eye crops from known video time segments.

Use this when you manually know a segment is open or closed. The script detects
eye landmarks, crops left/right eyes, and saves those crops into data/raw/open
or data/raw/closed for future CNN training.
"""
# cOPIES PUBLIC mrl DATASET IMAGES INTO 
# data/raw/open and data/raw/closed
import argparse
from pathlib import Path

import cv2
import dlib
from imutils import face_utils

from analyze_video_perclos_dlib81 import DEFAULT_PREDICTOR, crop_eye
from perclos_utils import CLASSES


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "raw"


def parse_segment(text: str) -> tuple[float, float, str]:
    """Convert a command-line segment like 300:330:closed into values."""
    start_text, end_text, label = text.split(":")
    if label not in CLASSES:
        raise ValueError(f"Unknown label {label}. Use one of: {', '.join(CLASSES)}")
    return float(start_text), float(end_text), label


def parse_args() -> argparse.Namespace:
    # The user can pass multiple --segment values in one command.
    parser = argparse.ArgumentParser(description="Export dlib eye crops from known video segments into labeled folders.")
    parser.add_argument("--video", required=True, help="Path to input video.")
    parser.add_argument("--predictor", default=str(DEFAULT_PREDICTOR), help="Path to dlib 81-point predictor.")
    parser.add_argument("--output-root", default=str(DATA_ROOT), help="Dataset root containing class folders.")
    parser.add_argument("--segment", action="append", required=True, help="Format: start_sec:end_sec:label")
    parser.add_argument("--sample-rate", type=float, default=5.0, help="Frames per second to sample.")
    parser.add_argument("--resize-scale", type=float, default=0.5, help="Resize scale for dlib detection.")
    parser.add_argument("--prefix", default="video12", help="Filename prefix for exported crops.")
    return parser.parse_args()


def export_eye_crops(
    video_path: Path,
    predictor_path: Path,
    output_root: Path,
    segments: list[tuple[float, float, str]],
    sample_rate: float,
    resize_scale: float,
    prefix: str,
) -> None:
    """Detect eyes in labeled video segments and save crops into training folders."""
    # Create dlib detector and landmark predictor.
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(str(predictor_path))
    # Open the input video.
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    # Convert sample-rate FPS into "process every N frames".
    sample_every_frames = max(1, round(fps / sample_rate))
    saved_count = 0
    skipped_count = 0

    for start_sec, end_sec, label in segments:
        # Save crops into data/raw/open or data/raw/closed.
        output_folder = output_root / label
        output_folder.mkdir(parents=True, exist_ok=True)
        start_frame = max(0, round(start_sec * fps))
        end_frame = max(start_frame, round(end_sec * fps))

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        frame_index = start_frame
        while frame_index <= end_frame:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_index % sample_every_frames == 0:
                working = frame
                if resize_scale != 1.0:
                    # Resize only for faster detection; crop coordinates are based on resized frame.
                    working = cv2.resize(frame, dsize=(0, 0), fx=resize_scale, fy=resize_scale)

                # Detect face landmarks on grayscale frame.
                gray = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)
                faces = detector(gray, 0)
                if faces:
                    # Use the largest detected face as the driver.
                    face = max(faces, key=lambda rect: rect.width() * rect.height())
                    points = face_utils.shape_to_np(predictor(gray, face))
                    if points.shape[0] >= 48:
                        timestamp = frame_index / fps
                        for side, eye_points in [("left", points[36:42]), ("right", points[42:48])]:
                            # Crop and save each eye separately.
                            crop = crop_eye(gray, eye_points)
                            filename = f"{prefix}_{label}_{timestamp:.2f}_{side}.png"
                            cv2.imwrite(str(output_folder / filename), crop)
                            saved_count += 1
                    else:
                        skipped_count += 1
                else:
                    skipped_count += 1

            frame_index += 1

    cap.release()
    print(f"Saved eye crops: {saved_count}")
    print(f"Skipped frames: {skipped_count}")


def main() -> None:
    args = parse_args()
    export_eye_crops(
        video_path=Path(args.video),
        predictor_path=Path(args.predictor),
        output_root=Path(args.output_root),
        segments=[parse_segment(item) for item in args.segment],
        sample_rate=args.sample_rate,
        resize_scale=args.resize_scale,
        prefix=args.prefix,
    )


if __name__ == "__main__":
    main()
