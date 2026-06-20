from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from tensorflow import keras

from perclos_utils import CLASSES, drowsiness_label, prepare_frame_for_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = PROJECT_ROOT / "models" / "eye_state_mobilenetv3.keras"
DEFAULT_OUTPUT = PROJECT_ROOT / "models" / "cnn_perclos_eye_detect_5fps.csv"
DEFAULT_DEBUG = PROJECT_ROOT / "models" / "eye_detect_debug"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calculate PERCLOS using detected eye crops instead of a fixed frame crop."
    )
    parser.add_argument("--video", required=True, help="Path to input video.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Path to trained open/closed eye-state model.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="CSV output path.")
    parser.add_argument("--sample-rate", type=float, default=5.0, help="Frames per second to sample.")
    parser.add_argument("--window-sec", type=float, default=30.0, help="PERCLOS window size in seconds.")
    parser.add_argument("--closed-threshold", type=float, default=0.60, help="Closed probability threshold.")
    parser.add_argument("--debug-dir", default=str(DEFAULT_DEBUG), help="Folder for debug frames.")
    parser.add_argument("--save-debug", action="store_true", help="Save example detected eye crops and failures.")
    parser.add_argument("--max-debug", type=int, default=200, help="Maximum number of debug images to save.")
    return parser.parse_args()


def load_cascades() -> tuple[cv2.CascadeClassifier, cv2.CascadeClassifier]:
    face_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    eye_path = Path(cv2.data.haarcascades) / "haarcascade_eye.xml"
    face_detector = cv2.CascadeClassifier(str(face_path))
    eye_detector = cv2.CascadeClassifier(str(eye_path))
    if face_detector.empty():
        raise RuntimeError(f"Could not load face cascade: {face_path}")
    if eye_detector.empty():
        raise RuntimeError(f"Could not load eye cascade: {eye_path}")
    return face_detector, eye_detector


def largest_box(boxes: np.ndarray) -> tuple[int, int, int, int] | None:
    if len(boxes) == 0:
        return None
    return tuple(max(boxes, key=lambda box: box[2] * box[3]))


def detect_eye_crops(
    frame: np.ndarray,
    face_detector: cv2.CascadeClassifier,
    eye_detector: cv2.CascadeClassifier,
) -> tuple[list[np.ndarray], str]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=5, minSize=(80, 80))
    face = largest_box(faces)
    if face is None:
        return [], "face_not_detected"

    x, y, w, h = face
    face_gray = gray[y : y + h, x : x + w]

    # Eyes are expected in the upper half of the detected face.
    upper_face = face_gray[: int(h * 0.62), :]
    eyes = eye_detector.detectMultiScale(
        upper_face,
        scaleFactor=1.08,
        minNeighbors=5,
        minSize=(18, 12),
    )
    if len(eyes) == 0:
        return [], "eyes_not_detected"

    sorted_eyes = sorted(eyes, key=lambda box: box[2] * box[3], reverse=True)[:2]
    crops = []
    for ex, ey, ew, eh in sorted_eyes:
        pad_x = int(ew * 0.25)
        pad_y = int(eh * 0.45)
        x1 = max(0, ex - pad_x)
        y1 = max(0, ey - pad_y)
        x2 = min(upper_face.shape[1], ex + ew + pad_x)
        y2 = min(upper_face.shape[0], ey + eh + pad_y)
        crop = upper_face[y1:y2, x1:x2]
        if crop.size:
            crops.append(crop)

    if not crops:
        return [], "invalid_eye_crop"
    return crops, "detected"


def predict_eye_state(model: keras.Model, eye_crops: list[np.ndarray], closed_threshold: float) -> tuple[str, float]:
    closed_index = CLASSES.index("closed")
    closed_probs = []
    for crop in eye_crops:
        model_input = np.expand_dims(prepare_frame_for_model(crop), axis=0)
        probabilities = model.predict(model_input, verbose=0)[0]
        closed_probs.append(float(probabilities[closed_index]))

    avg_closed_probability = float(np.mean(closed_probs)) if closed_probs else 0.0
    state = "closed" if avg_closed_probability >= closed_threshold else "open"
    return state, avg_closed_probability


def save_debug_image(
    output_dir: Path,
    frame: np.ndarray,
    timestamp_sec: float,
    state: str,
    reason: str,
    count: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    image_path = output_dir / f"{count:04d}_{timestamp_sec:07.2f}s_{state}_{reason}.png"
    cv2.imwrite(str(image_path), frame)


def main() -> None:
    args = parse_args()
    video_path = Path(args.video)
    model_path = Path(args.model)
    output_path = Path(args.output)
    debug_dir = Path(args.debug_dir)

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    model = keras.models.load_model(model_path)
    face_detector, eye_detector = load_cascades()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    sample_every_frames = max(1, round(fps / args.sample_rate))
    window_samples: list[dict[str, str | float]] = []
    rows: list[dict[str, str | int | float]] = []
    frame_index = 0
    debug_count = 0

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

    samples_per_window = max(1, round(args.window_sec * args.sample_rate))
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_index % sample_every_frames == 0:
            timestamp_sec = frame_index / fps
            eye_crops, reason = detect_eye_crops(frame, face_detector, eye_detector)
            if eye_crops:
                state, closed_probability = predict_eye_state(model, eye_crops, args.closed_threshold)
            else:
                state, closed_probability = "not_detected", 0.0

            window_samples.append(
                {
                    "state": state,
                    "closed_probability": closed_probability,
                    "reason": reason,
                }
            )

            if args.save_debug and debug_count < args.max_debug and (state == "closed" or state == "not_detected"):
                save_debug_image(debug_dir, frame, timestamp_sec, state, reason, debug_count + 1)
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

    print(f"Saved detected-eye PERCLOS results to {output_path}")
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
