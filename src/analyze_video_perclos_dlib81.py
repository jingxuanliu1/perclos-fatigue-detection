from __future__ import annotations

"""Older dlib-based PERCLOS analysis helper.

The final demo does not use this file as the main program anymore, but it still
imports two important things from here:
- DEFAULT_PREDICTOR: the dlib 81-point landmark model path.
- crop_eye(): the helper that crops one eye using landmark points.
"""

import argparse
import csv
from pathlib import Path

import cv2
import dlib
import numpy as np
from imutils import face_utils
from tensorflow import keras

from perclos_utils import CLASSES, drowsiness_label, prepare_frame_for_model


# PROJECT_ROOT is the research/ folder.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ROOT is the parent folder containing the reference-code folder and input videos.
ROOT = PROJECT_ROOT.parents[0]

# Default model/output paths for this older analysis script.
DEFAULT_MODEL = PROJECT_ROOT / "models" / "eye_state_mobilenetv3.keras"
DEFAULT_PREDICTOR = ROOT / "reference code(" / "code (2)" / "code" / "shape_predictor_81_face_landmarks.dat"
DEFAULT_OUTPUT = PROJECT_ROOT / "models" / "cnn_perclos_dlib81_5fps.csv"
DEFAULT_DEBUG = PROJECT_ROOT / "models" / "dlib81_debug_5fps"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PERCLOS analysis using dlib 81-point face landmarks.")
    parser.add_argument("--video", required=True, help="Path to input video.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Path to trained open/closed eye-state model.")
    parser.add_argument("--predictor", default=str(DEFAULT_PREDICTOR), help="Path to dlib 81-point predictor .dat.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="CSV output path.")
    parser.add_argument("--sample-rate", type=float, default=5.0, help="Frames per second to sample.")
    parser.add_argument("--window-sec", type=float, default=30.0, help="PERCLOS window size in seconds.")
    parser.add_argument("--closed-threshold", type=float, default=0.60, help="Closed probability threshold.")
    parser.add_argument("--debug-dir", default=str(DEFAULT_DEBUG), help="Folder for debug images.")
    parser.add_argument("--save-debug", action="store_true", help="Save closed/not-detected debug images.")
    parser.add_argument("--max-debug", type=int, default=250, help="Maximum debug images to save.")
    parser.add_argument("--resize-scale", type=float, default=0.5, help="Resize video frames before detection.")
    return parser.parse_args()


def crop_eye(gray: np.ndarray, eye_points: np.ndarray, image_size: tuple[int, int] = (64, 32)) -> np.ndarray | None:
    """Crop one eye from a grayscale frame using six dlib eye landmark points."""
    # Find the smallest rectangle that contains all eye landmark points.
    x1, y1 = np.amin(eye_points, axis=0)
    x2, y2 = np.amax(eye_points, axis=0)
    # Find the center of that rectangle.
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2

    # Make the crop wider/taller than the exact landmark box so eyelids are included.
    width = max((x2 - x1) * 1.8, 12)
    height = max(width * image_size[1] / image_size[0], (y2 - y1) * 2.4, 8)
    # Convert center/size into crop boundaries.
    min_x = int(round(cx - width / 2))
    max_x = int(round(cx + width / 2))
    min_y = int(round(cy - height / 2))
    max_y = int(round(cy + height / 2))

    # Clamp crop boundaries so they stay inside the image.
    min_x = max(0, min_x)
    min_y = max(0, min_y)
    max_x = min(gray.shape[1], max_x)
    max_y = min(gray.shape[0], max_y)

    if max_x <= min_x or max_y <= min_y:
        return None
    # Slice the grayscale image to extract the eye crop.
    crop = gray[min_y:max_y, min_x:max_x]
    if crop.size == 0:
        return None
    return crop


def detect_eye_crops(
    frame: np.ndarray,
    detector: dlib.fhog_object_detector,
    predictor: dlib.shape_predictor,
    resize_scale: float,
) -> tuple[list[np.ndarray], str, np.ndarray]:
    working = frame
    if resize_scale != 1.0:
        working = cv2.resize(frame, dsize=(0, 0), fx=resize_scale, fy=resize_scale)
    gray = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)
    faces = detector(gray, 0)
    if len(faces) == 0:
        return [], "face_not_detected", working

    face = max(faces, key=lambda rect: rect.width() * rect.height())
    shape = predictor(gray, face)
    points = face_utils.shape_to_np(shape)
    if points.shape[0] < 48:
        return [], "landmarks_failed", working

    left_eye = crop_eye(gray, points[36:42])
    right_eye = crop_eye(gray, points[42:48])
    crops = [crop for crop in [left_eye, right_eye] if crop is not None]
    if not crops:
        return [], "eye_crop_failed", working
    return crops, "detected", working


def predict_eye_state(model: keras.Model, eye_crops: list[np.ndarray], closed_threshold: float) -> tuple[str, float]:
    closed_index = CLASSES.index("closed")
    probs = []
    for crop in eye_crops:
        model_input = np.expand_dims(prepare_frame_for_model(crop), axis=0)
        probabilities = model.predict(model_input, verbose=0)[0]
        probs.append(float(probabilities[closed_index]))

    closed_probability = float(np.mean(probs)) if probs else 0.0
    return ("closed" if closed_probability >= closed_threshold else "open"), closed_probability


def save_debug_image(
    output_dir: Path,
    image: np.ndarray,
    timestamp_sec: float,
    state: str,
    reason: str,
    count: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{count:04d}_{timestamp_sec:07.2f}s_{state}_{reason}.png"
    cv2.imwrite(str(path), image)


def main() -> None:
    args = parse_args()
    video_path = Path(args.video)
    model_path = Path(args.model)
    predictor_path = Path(args.predictor)
    output_path = Path(args.output)
    debug_dir = Path(args.debug_dir)

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not predictor_path.exists():
        raise FileNotFoundError(f"dlib predictor not found: {predictor_path}")

    model = keras.models.load_model(model_path)
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(str(predictor_path))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    sample_every_frames = max(1, round(fps / args.sample_rate))
    samples_per_window = max(1, round(args.window_sec * args.sample_rate))

    frame_index = 0
    debug_count = 0
    window_samples: list[dict[str, str | float]] = []
    rows: list[dict[str, str | int | float]] = []

    def flush_window(final: bool = False) -> None:
        nonlocal window_samples, rows
        if not window_samples:
            return
        window_number = len(rows) + 1
        start_sec = (window_number - 1) * args.window_sec
        end_sec = start_sec + (len(window_samples) / args.sample_rate if final else args.window_sec)
        valid = [item for item in window_samples if item["state"] in {"open", "closed"}]
        closed_count = sum(item["state"] == "closed" for item in valid)
        valid_count = len(valid)
        invalid_count = len(window_samples) - valid_count
        perclos = closed_count / valid_count if valid_count else 0.0
        avg_closed_probability = float(np.mean([item["closed_probability"] for item in valid])) if valid else 0.0
        rows.append(
            {
                "window": window_number,
                "start_sec": round(start_sec, 2),
                "end_sec": round(end_sec, 2),
                "samples": len(window_samples),
                "valid_samples": valid_count,
                "invalid_samples": invalid_count,
                "closed_frames": closed_count,
                "perclos": round(perclos, 4),
                "perclos_percent": round(perclos * 100, 2),
                "avg_closed_probability": round(avg_closed_probability, 4),
                "drowsiness": drowsiness_label(perclos) if valid_count else "not_detected",
            }
        )
        window_samples = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_index % sample_every_frames == 0:
            timestamp_sec = frame_index / fps
            crops, reason, debug_image = detect_eye_crops(frame, detector, predictor, args.resize_scale)
            if crops:
                state, closed_probability = predict_eye_state(model, crops, args.closed_threshold)
            else:
                state, closed_probability = "not_detected", 0.0

            window_samples.append(
                {
                    "state": state,
                    "closed_probability": closed_probability,
                    "reason": reason,
                }
            )

            if args.save_debug and debug_count < args.max_debug and state in {"closed", "not_detected"}:
                save_debug_image(debug_dir, debug_image, timestamp_sec, state, reason, debug_count + 1)
                debug_count += 1

            if len(window_samples) == samples_per_window:
                flush_window()

        frame_index += 1

    cap.release()
    flush_window(final=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "window",
                "start_sec",
                "end_sec",
                "samples",
                "valid_samples",
                "invalid_samples",
                "closed_frames",
                "perclos",
                "perclos_percent",
                "avg_closed_probability",
                "drowsiness",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved dlib81 PERCLOS results to {output_path}")
    if args.save_debug:
        print(f"Saved {debug_count} debug images to {debug_dir}")
    for row in rows:
        print(
            f"Window {row['window']}: {row['perclos_percent']}% closed, "
            f"valid={row['valid_samples']}/{row['samples']}, "
            f"invalid={row['invalid_samples']}, drowsiness={row['drowsiness']}"
        )


if __name__ == "__main__":
    main()
