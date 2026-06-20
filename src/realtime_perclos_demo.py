from __future__ import annotations

import argparse
import csv
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from tensorflow import keras

from analyze_video_perclos_dlib81 import DEFAULT_PREDICTOR, detect_eye_crops, predict_eye_state
from perclos_utils import drowsiness_label


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROOT = PROJECT_ROOT.parents[0]
DEFAULT_VIDEO = ROOT / "20260415-133536 (1).mp4"
DEFAULT_MODEL = PROJECT_ROOT / "models" / "eye_state_mobilenetv3.keras"
DEFAULT_OUTPUT_VIDEO = PROJECT_ROOT / "models" / "realtime_perclos_demo.mp4"
DEFAULT_OUTPUT_CSV = PROJECT_ROOT / "models" / "realtime_perclos_demo.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a real-time style PERCLOS visualization video.")
    parser.add_argument("--video", default=str(DEFAULT_VIDEO), help="Path to input driver video.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Path to trained open/closed eye-state model.")
    parser.add_argument("--predictor", default=str(DEFAULT_PREDICTOR), help="Path to dlib 81-point predictor.")
    parser.add_argument("--output-video", default=str(DEFAULT_OUTPUT_VIDEO), help="Output MP4 path.")
    parser.add_argument("--output-csv", default=str(DEFAULT_OUTPUT_CSV), help="Output CSV path.")
    parser.add_argument("--sample-rate", type=float, default=5.0, help="Model prediction rate in FPS.")
    parser.add_argument("--window-sec", type=float, default=30.0, help="Sliding PERCLOS window size.")
    parser.add_argument("--update-sec", type=float, default=1.0, help="How often to update displayed PERCLOS.")
    parser.add_argument("--closed-threshold", type=float, default=0.60, help="Closed probability threshold.")
    parser.add_argument("--resize-scale", type=float, default=0.5, help="Resize scale for dlib detection.")
    parser.add_argument("--display-width", type=int, default=960, help="Displayed video width in output.")
    parser.add_argument("--panel-width", type=int, default=480, help="Right-side graph/status panel width.")
    parser.add_argument("--max-sec", type=float, default=0.0, help="Optional maximum seconds to process.")
    parser.add_argument("--show", action="store_true", help="Show the visualization window while processing.")
    return parser.parse_args()


def calculate_perclos(recent_predictions: deque[dict[str, float | str]]) -> tuple[float, int, int, int]:
    valid = [item for item in recent_predictions if item["state"] in {"open", "closed"}]
    closed_count = sum(item["state"] == "closed" for item in valid)
    valid_count = len(valid)
    invalid_count = len(recent_predictions) - valid_count
    perclos = closed_count / valid_count if valid_count else 0.0
    return perclos, closed_count, valid_count, invalid_count


def draw_text_block(
    canvas: np.ndarray,
    lines: list[tuple[str, tuple[int, int, int]]],
    origin: tuple[int, int],
    line_height: int = 34,
) -> None:
    x, y = origin
    for index, (text, color) in enumerate(lines):
        cv2.putText(
            canvas,
            text,
            (x, y + index * line_height),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2,
            cv2.LINE_AA,
        )


def draw_graph(
    panel: np.ndarray,
    history: list[tuple[float, float]],
    origin: tuple[int, int],
    size: tuple[int, int],
) -> None:
    x, y = origin
    width, height = size
    cv2.rectangle(panel, (x, y), (x + width, y + height), (70, 70, 70), 1)
    cv2.putText(panel, "PERCLOS Trend", (x, y - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 230, 230), 2)

    for ratio, label in [(0.0, "0%"), (0.5, "50%"), (1.0, "100%")]:
        yy = int(y + height - ratio * height)
        cv2.line(panel, (x, yy), (x + width, yy), (45, 45, 45), 1)
        cv2.putText(panel, label, (x + width + 8, yy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

    if len(history) < 2:
        return

    max_points = max(2, width)
    points = history[-max_points:]
    graph_points = []
    for index, (_, perclos) in enumerate(points):
        px = x + int(index * width / max(1, len(points) - 1))
        py = y + height - int(np.clip(perclos, 0.0, 1.0) * height)
        graph_points.append((px, py))

    for point_a, point_b in zip(graph_points, graph_points[1:]):
        cv2.line(panel, point_a, point_b, (0, 220, 255), 2)


def compose_frame(
    frame: np.ndarray,
    current_state: str,
    closed_probability: float,
    perclos: float,
    closed_count: int,
    valid_count: int,
    invalid_count: int,
    timestamp_sec: float,
    history: list[tuple[float, float]],
    display_width: int,
    panel_width: int,
) -> np.ndarray:
    scale = display_width / frame.shape[1]
    display_height = int(frame.shape[0] * scale)
    video = cv2.resize(frame, (display_width, display_height))
    panel = np.full((display_height, panel_width, 3), (24, 28, 32), dtype=np.uint8)

    state_colors = {
        "open": (80, 220, 120),
        "closed": (80, 80, 255),
        "not_detected": (80, 190, 255),
        "waiting": (180, 180, 180),
    }
    state_color = state_colors.get(current_state, (230, 230, 230))
    drowsiness = drowsiness_label(perclos) if valid_count else "not_detected"

    cv2.rectangle(video, (20, 20), (display_width - 20, 150), (0, 0, 0), -1)
    cv2.putText(video, f"Eye State: {current_state}", (38, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, state_color, 2)
    cv2.putText(video, f"Closed Probability: {closed_probability:.2f}", (38, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (245, 245, 245), 2)
    cv2.putText(video, f"PERCLOS: {perclos * 100:.2f}% ({drowsiness})", (38, 132), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 220, 255), 2)

    draw_text_block(
        panel,
        [
            ("Real-Time PERCLOS", (255, 255, 255)),
            (f"Time: {timestamp_sec:.1f}s", (220, 220, 220)),
            (f"Window: last 30s", (220, 220, 220)),
            (f"Closed / Valid: {closed_count}/{valid_count}", (220, 220, 220)),
            (f"Invalid Frames: {invalid_count}", (220, 220, 220)),
            (f"PERCLOS: {perclos * 100:.2f}%", (0, 220, 255)),
            (f"Drowsiness: {drowsiness}", state_color),
        ],
        (28, 48),
    )
    draw_graph(panel, history, (32, 320), (panel_width - 90, max(180, display_height - 380)))
    return np.hstack([video, panel])


def main() -> None:
    args = parse_args()
    video_path = Path(args.video)
    model_path = Path(args.model)
    predictor_path = Path(args.predictor)
    output_video_path = Path(args.output_video)
    output_csv_path = Path(args.output_csv)

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not predictor_path.exists():
        raise FileNotFoundError(f"dlib predictor not found: {predictor_path}")

    import dlib

    model = keras.models.load_model(model_path)
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(str(predictor_path))
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    source_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    source_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    output_height = int(source_height * (args.display_width / source_width))
    output_size = (args.display_width + args.panel_width, output_height)
    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        output_size,
    )

    sample_every_frames = max(1, round(fps / args.sample_rate))
    update_every_frames = max(1, round(fps * args.update_sec))
    recent_predictions: deque[dict[str, float | str]] = deque()
    perclos_history: list[tuple[float, float]] = []
    rows: list[dict[str, float | int | str]] = []

    frame_index = 0
    current_state = "waiting"
    current_probability = 0.0
    current_perclos = 0.0
    closed_count = 0
    valid_count = 0
    invalid_count = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        timestamp_sec = frame_index / fps
        if args.max_sec > 0 and timestamp_sec >= args.max_sec:
            break

        if frame_index % sample_every_frames == 0:
            crops, reason, _ = detect_eye_crops(frame, detector, predictor, args.resize_scale)
            if crops:
                current_state, current_probability = predict_eye_state(model, crops, args.closed_threshold)
            else:
                current_state, current_probability = "not_detected", 0.0

            recent_predictions.append(
                {
                    "timestamp": timestamp_sec,
                    "state": current_state,
                    "closed_probability": current_probability,
                    "reason": reason,
                }
            )

        while recent_predictions and float(recent_predictions[0]["timestamp"]) < timestamp_sec - args.window_sec:
            recent_predictions.popleft()

        if frame_index % update_every_frames == 0:
            current_perclos, closed_count, valid_count, invalid_count = calculate_perclos(recent_predictions)
            perclos_history.append((timestamp_sec, current_perclos))
            rows.append(
                {
                    "timestamp_sec": round(timestamp_sec, 2),
                    "state": current_state,
                    "closed_probability": round(current_probability, 4),
                    "closed_count": closed_count,
                    "valid_count": valid_count,
                    "invalid_count": invalid_count,
                    "perclos": round(current_perclos, 4),
                    "perclos_percent": round(current_perclos * 100, 2),
                    "drowsiness": drowsiness_label(current_perclos) if valid_count else "not_detected",
                }
            )

        output_frame = compose_frame(
            frame,
            current_state,
            current_probability,
            current_perclos,
            closed_count,
            valid_count,
            invalid_count,
            timestamp_sec,
            perclos_history,
            args.display_width,
            args.panel_width,
        )
        writer.write(output_frame)

        if args.show:
            cv2.imshow("Real-Time PERCLOS Monitor", output_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        frame_index += 1

    cap.release()
    writer.release()
    if args.show:
        cv2.destroyAllWindows()

    with output_csv_path.open("w", newline="", encoding="utf-8") as file:
        writer_csv = csv.DictWriter(
            file,
            fieldnames=[
                "timestamp_sec",
                "state",
                "closed_probability",
                "closed_count",
                "valid_count",
                "invalid_count",
                "perclos",
                "perclos_percent",
                "drowsiness",
            ],
        )
        writer_csv.writeheader()
        writer_csv.writerows(rows)

    print(f"Saved visualization video to {output_video_path}")
    print(f"Saved sliding-window PERCLOS CSV to {output_csv_path}")


if __name__ == "__main__":
    main()
