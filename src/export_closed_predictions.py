from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from tensorflow import keras

from perclos_utils import CLASSES, center_eye_region, prepare_frame_for_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = PROJECT_ROOT / "models" / "eye_state_mobilenetv3.keras"
DEFAULT_OUTPUT = PROJECT_ROOT / "models" / "closed_prediction_debug"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export video frames that the CNN predicts as closed-eye.")
    parser.add_argument("--video", required=True, help="Path to input video.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Path to trained eye-state model.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output folder for debug images.")
    parser.add_argument("--sample-rate", type=float, default=5.0, help="Frames per second to sample.")
    parser.add_argument("--closed-threshold", type=float, default=0.60, help="Minimum closed probability to export.")
    parser.add_argument("--max-exports", type=int, default=300, help="Maximum number of closed frames to save.")
    parser.add_argument("--crop-x1", type=float, default=0.20, help="Left crop boundary as a ratio of frame width.")
    parser.add_argument("--crop-y1", type=float, default=0.20, help="Top crop boundary as a ratio of frame height.")
    parser.add_argument("--crop-x2", type=float, default=0.80, help="Right crop boundary as a ratio of frame width.")
    parser.add_argument("--crop-y2", type=float, default=0.55, help="Bottom crop boundary as a ratio of frame height.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    video_path = Path(args.video)
    model_path = Path(args.model)
    output_dir = Path(args.output)

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    model = keras.models.load_model(model_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    sample_every_frames = max(1, round(fps / args.sample_rate))
    closed_index = CLASSES.index("closed")
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str | int | float]] = []
    frame_index = 0
    saved_count = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_index % sample_every_frames == 0:
            timestamp_sec = frame_index / fps
            window = int(timestamp_sec // 30) + 1
            eye_region = center_eye_region(
                frame,
                args.crop_x1,
                args.crop_y1,
                args.crop_x2,
                args.crop_y2,
            )
            model_input = np.expand_dims(prepare_frame_for_model(eye_region), axis=0)
            probabilities = model.predict(model_input, verbose=0)[0]
            closed_probability = float(probabilities[closed_index])

            if closed_probability >= args.closed_threshold:
                image_name = f"window_{window:03d}_time_{timestamp_sec:07.2f}s_prob_{closed_probability:.2f}.png"
                image_path = output_dir / image_name
                cv2.imwrite(str(image_path), eye_region)
                rows.append(
                    {
                        "window": window,
                        "timestamp_sec": round(timestamp_sec, 2),
                        "frame_index": frame_index,
                        "closed_probability": round(closed_probability, 4),
                        "image_path": str(image_path),
                    }
                )
                saved_count += 1
                if saved_count >= args.max_exports:
                    break

        frame_index += 1

    cap.release()

    csv_path = output_dir / "closed_predictions.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["window", "timestamp_sec", "frame_index", "closed_probability", "image_path"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {saved_count} closed-prediction images to {output_dir}")
    print(f"Saved debug CSV to {csv_path}")


if __name__ == "__main__":
    main()
