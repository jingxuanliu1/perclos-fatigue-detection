from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from tensorflow import keras

from perclos_utils import CLASSES, center_eye_region, drowsiness_label, perclos_from_states, prepare_frame_for_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "eye_state_mobilenetv3.keras"
OUTPUT_PATH = PROJECT_ROOT / "models" / "perclos_results.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze a video and calculate PERCLOS over time windows.")
    parser.add_argument("--video", required=True, help="Path to input video.")
    parser.add_argument("--model", default=str(MODEL_PATH), help="Path to trained eye-state model.")
    parser.add_argument("--output", default=str(OUTPUT_PATH), help="CSV output path.")
    parser.add_argument("--window-sec", type=float, default=30.0, help="PERCLOS window size in seconds.")
    parser.add_argument("--sample-rate", type=float, default=5.0, help="Frames per second to sample from the video.")
    parser.add_argument("--closed-threshold", type=float, default=0.60, help="Minimum closed probability to count as closed.")
    parser.add_argument("--crop-x1", type=float, default=0.20, help="Left crop boundary as a ratio of frame width.")
    parser.add_argument("--crop-y1", type=float, default=0.20, help="Top crop boundary as a ratio of frame height.")
    parser.add_argument("--crop-x2", type=float, default=0.80, help="Right crop boundary as a ratio of frame width.")
    parser.add_argument("--crop-y2", type=float, default=0.55, help="Bottom crop boundary as a ratio of frame height.")
    return parser.parse_args()


def predict_frame_state(
    model: keras.Model,
    frame: np.ndarray,
    closed_threshold: float,
    crop: tuple[float, float, float, float],
) -> tuple[str, float]:
    eye_region = center_eye_region(frame, *crop)
    model_input = np.expand_dims(prepare_frame_for_model(eye_region), axis=0)
    probabilities = model.predict(model_input, verbose=0)[0]
    closed_index = CLASSES.index("closed")
    closed_probability = float(probabilities[closed_index])
    state = "closed" if closed_probability >= closed_threshold else "open"
    return state, closed_probability


def main() -> None:
    args = parse_args()
    video_path = Path(args.video)
    model_path = Path(args.model)
    output_path = Path(args.output)

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}. Run train_eye_state_transfer.py first.")

    model = keras.models.load_model(model_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    sample_every_frames = max(1, round(fps / args.sample_rate))
    window_samples = max(1, round(args.window_sec * args.sample_rate))

    frame_index = 0
    sampled_states: list[str] = []
    sampled_probs: list[float] = []
    rows: list[dict[str, float | int | str]] = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_index % sample_every_frames == 0:
            state, closed_probability = predict_frame_state(
                model,
                frame,
                args.closed_threshold,
                (args.crop_x1, args.crop_y1, args.crop_x2, args.crop_y2),
            )
            sampled_states.append(state)
            sampled_probs.append(closed_probability)

            if len(sampled_states) == window_samples:
                window_number = len(rows) + 1
                start_sec = (window_number - 1) * args.window_sec
                end_sec = window_number * args.window_sec
                perclos = perclos_from_states(sampled_states)
                rows.append(
                    {
                        "window": window_number,
                        "start_sec": round(start_sec, 2),
                        "end_sec": round(end_sec, 2),
                        "samples": len(sampled_states),
                        "perclos": round(perclos, 4),
                        "perclos_percent": round(perclos * 100, 2),
                        "avg_closed_probability": round(float(np.mean(sampled_probs)), 4),
                        "drowsiness": drowsiness_label(perclos),
                    }
                )
                sampled_states = []
                sampled_probs = []

        frame_index += 1

    if sampled_states:
        window_number = len(rows) + 1
        start_sec = (window_number - 1) * args.window_sec
        end_sec = start_sec + len(sampled_states) / args.sample_rate
        perclos = perclos_from_states(sampled_states)
        rows.append(
            {
                "window": window_number,
                "start_sec": round(start_sec, 2),
                "end_sec": round(end_sec, 2),
                "samples": len(sampled_states),
                "perclos": round(perclos, 4),
                "perclos_percent": round(perclos * 100, 2),
                "avg_closed_probability": round(float(np.mean(sampled_probs)), 4),
                "drowsiness": drowsiness_label(perclos),
            }
        )

    cap.release()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "window",
                "start_sec",
                "end_sec",
                "samples",
                "perclos",
                "perclos_percent",
                "avg_closed_probability",
                "drowsiness",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved PERCLOS results to {output_path}")
    for row in rows:
        print(
            f"Window {row['window']}: {row['perclos_percent']}% closed, "
            f"drowsiness={row['drowsiness']}"
        )


if __name__ == "__main__":
    main()
