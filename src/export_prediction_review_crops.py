from __future__ import annotations

"""Export suspicious predicted-closed eye crops for manual review.

This script helps improve the dataset. It finds eye crops that the model thinks
are closed, saves the raw crop, and saves a preview image with the original
frame beside the crop. You can review those images and move mistakes into the
correct training folder.
"""
#If I know a video segment is open or closed,
#  this crops eyes from that segment and saves
#  them into the correct folder.


import argparse
import csv
from pathlib import Path

import cv2
import dlib
import numpy as np
from imutils import face_utils
from tensorflow import keras

from analyze_video_perclos_dlib81 import DEFAULT_PREDICTOR, crop_eye
from perclos_utils import CLASSES, prepare_frame_for_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "review" / "predicted_closed"
BINARY_CLASSES = ["open", "closed"]


def parse_args() -> argparse.Namespace:
    # Command-line options control which video section is reviewed and how many crops are saved.
    parser = argparse.ArgumentParser(description="Export eye crops that the CNN predicts as closed for human review.")
    parser.add_argument("--video", required=True, help="Path to input video.")
    parser.add_argument("--model", required=True, help="Path to trained CNN model.")
    parser.add_argument("--predictor", default=str(DEFAULT_PREDICTOR), help="Path to dlib 81-point predictor.")
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT), help="Where review crops are saved.")
    parser.add_argument("--start-sec", type=float, default=0.0, help="Start time in seconds.")
    parser.add_argument("--max-sec", type=float, default=60.0, help="Seconds to process.")
    parser.add_argument("--sample-rate", type=float, default=2.0, help="Frames per second to sample.")
    parser.add_argument("--resize-scale", type=float, default=0.5, help="Resize scale for dlib detection.")
    parser.add_argument("--closed-threshold", type=float, default=0.60, help="Minimum closed probability to export.")
    parser.add_argument("--max-items", type=int, default=300, help="Maximum eye crops to export.")
    return parser.parse_args()


def model_classes(model: keras.Model) -> list[str]:
    """Return class names that match the loaded model output size."""
    output_count = int(model.output_shape[-1])
    if output_count == 2:
        return BINARY_CLASSES
    if output_count == len(CLASSES):
        return CLASSES
    raise ValueError(f"Model output has {output_count} classes, but expected 2 or {len(CLASSES)}.")


def predict_eye(model: keras.Model, classes: list[str], crop: np.ndarray) -> tuple[str, float]:
    """Run CNN prediction on one eye crop and return label plus closed probability."""
    closed_index = classes.index("closed")
    # Convert crop into the same 64x32 grayscale format used in training.
    model_input = np.expand_dims(prepare_frame_for_model(crop), axis=0)
    probabilities = model.predict(model_input, verbose=0)[0]
    closed_probability = float(probabilities[closed_index])
    label = classes[int(np.argmax(probabilities))]
    return label, closed_probability


def write_review_image(
    output_path: Path,
    frame: np.ndarray,
    crop: np.ndarray,
    side: str,
    timestamp_sec: float,
    label: str,
    closed_probability: float,
) -> None:
    """Create one review preview image that combines full frame and eye crop."""
    preview_width = 520
    # Resize full frame so review images are not huge.
    scale = preview_width / frame.shape[1]
    preview = cv2.resize(frame, (preview_width, int(frame.shape[0] * scale)))

    crop_display = cv2.resize(crop, (260, 110))
    if crop_display.ndim == 2:
        # Convert grayscale crop to BGR so OpenCV can draw colored labels.
        crop_display = cv2.cvtColor(crop_display, cv2.COLOR_GRAY2BGR)

    canvas_height = max(preview.shape[0], 190)
    canvas = np.full((canvas_height, preview_width + 300, 3), 20, dtype=np.uint8)
    canvas[: preview.shape[0], :preview_width] = preview
    canvas[40:150, preview_width + 20 : preview_width + 280] = crop_display
    cv2.rectangle(canvas, (preview_width + 20, 40), (preview_width + 280, 150), (80, 80, 255), 2)
    cv2.putText(canvas, f"t={timestamp_sec:.2f}s {side}", (preview_width + 20, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1)
    cv2.putText(canvas, f"{label} {closed_probability:.2f}", (preview_width + 20, 178), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 80, 255), 2)
    cv2.imwrite(str(output_path), canvas)


def main() -> None:
    # Load command-line options, model, detector, predictor, and video.
    args = parse_args()
    video_path = Path(args.video)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / "manifest.csv"

    model = keras.models.load_model(args.model)
    classes = model_classes(model)
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(str(args.predictor))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    sample_every_frames = max(1, round(fps / args.sample_rate))
    start_frame = max(0, round(args.start_sec * fps))
    end_frame = round((args.start_sec + args.max_sec) * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    rows: list[dict[str, str | float]] = []
    saved_count = 0
    frame_index = start_frame
    while frame_index <= end_frame and saved_count < args.max_items:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_index % sample_every_frames == 0:
            timestamp_sec = frame_index / fps
            working = frame
            if args.resize_scale != 1.0:
                # Use a smaller frame for faster dlib detection.
                working = cv2.resize(frame, dsize=(0, 0), fx=args.resize_scale, fy=args.resize_scale)

            gray = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)
            faces = detector(gray, 0)
            if faces:
                # Select largest face, then crop both eyes.
                face = max(faces, key=lambda rect: rect.width() * rect.height())
                points = face_utils.shape_to_np(predictor(gray, face))
                if points.shape[0] >= 48:
                    for side, eye_points in [("left", points[36:42]), ("right", points[42:48])]:
                        eye_crop = crop_eye(gray, eye_points)
                        label, closed_probability = predict_eye(model, classes, eye_crop)
                        if label == "closed" or closed_probability >= args.closed_threshold:
                            # Save both the raw crop and a human-friendly preview image.
                            stem = f"review_{saved_count:04d}_{timestamp_sec:.2f}s_{side}_{label}_{closed_probability:.2f}"
                            crop_path = output_root / f"{stem}_crop.png"
                            preview_path = output_root / f"{stem}_preview.png"
                            cv2.imwrite(str(crop_path), eye_crop)
                            write_review_image(preview_path, frame, eye_crop, side, timestamp_sec, label, closed_probability)
                            rows.append(
                                {
                                    "timestamp_sec": round(timestamp_sec, 2),
                                    "side": side,
                                    "prediction": label,
                                    "closed_probability": round(closed_probability, 4),
                                    "crop_path": str(crop_path),
                                    "preview_path": str(preview_path),
                                }
                            )
                            saved_count += 1
                            if saved_count >= args.max_items:
                                break

        frame_index += 1

    cap.release()
    with manifest_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["timestamp_sec", "side", "prediction", "closed_probability", "crop_path", "preview_path"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved review items: {saved_count}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
