from __future__ import annotations

"""Final video-based PERCLOS visualization pipeline.

This module is the main runnable demo. It loads the trained eye-state model,
reads a driver video or webcam stream, detects face landmarks with dlib, crops
the left and right eyes, predicts open/closed eye state, applies correction
rules, calculates sliding-window PERCLOS, and saves an annotated MP4 plus a CSV.

Project interaction:
input video/webcam + trained eye model + dlib predictor -> this file -> output MP4 + CSV.

This file is function-based, not class-based. The important functions are read
in the same order as the pipeline: detect eyes, predict eye state, apply rules,
combine both eyes into one frame state, calculate PERCLOS, then draw output.
"""

import argparse
import csv
import time
from collections import deque
from pathlib import Path

import cv2
import dlib
import numpy as np
from imutils import face_utils
from tensorflow import keras

from analyze_video_perclos_dlib81 import DEFAULT_PREDICTOR, crop_eye
from perclos_utils import CLASSES, drowsiness_label, prepare_frame_for_model


# Main demo script review map:
# 1. parse_args() defines the command-line switches, including the webcam switch.
# 2. main() chooses either video-file mode or live-webcam mode.
# 3. detect_named_eye_crops() uses dlib landmarks to crop left and right eyes.
# 4. predict_single_eye() sends each crop into the MobileNetV3 eye model.
# 5. decide_eye_state() and the rule functions combine CNN probability with EAR.
# 6. calculate_perclos() calculates closed samples / valid samples in the window.
# 7. compose_frame() draws video, left/right eye crops, PERCLOS text, and graph.
# PROJECT_ROOT is the research/ folder that contains src/, models/, and data/.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ROOT is the parent folder that contains input videos such as 9.mp4, 10.mp4, 11.mp4, 12.mp4.
ROOT = PROJECT_ROOT.parents[0]

# Default paths are used only if the user does not pass command-line arguments.
DEFAULT_VIDEO = ROOT / "20260415-133536 (1).mp4"
DEFAULT_MODEL = PROJECT_ROOT / "models" / "eye_state_mobilenetv3.keras"
DEFAULT_OUTPUT_VIDEO = PROJECT_ROOT / "models" / "realtime_perclos_demo_eyes.mp4"
DEFAULT_OUTPUT_CSV = PROJECT_ROOT / "models" / "realtime_perclos_demo_eyes.csv"

# Current final model has two classes. Older experimental models may have more.
BINARY_CLASSES = ["open", "closed"]


def parse_args() -> argparse.Namespace:
    """Define every command-line option used by video mode and live webcam mode."""
    # argparse lets us run the same script on different videos/models without editing code.
    parser = argparse.ArgumentParser(description="Real-time style PERCLOS demo with left/right eye crop display.")
    # --video is used only when --camera-index stays at -1.
    parser.add_argument("--video", default=str(DEFAULT_VIDEO), help="Path to input driver video.")
    # --camera-index is the key live-webcam addition:
    # -1 means use the video file path.
    # 0 means use the default webcam.
    # 1 means use a second webcam if the computer has one.
    parser.add_argument("--camera-index", type=int, default=-1, help="Use webcam instead of video file. Example: 0 means default webcam.")
    # Optional webcam size controls. Leaving them at 0 lets OpenCV use the camera default.
    parser.add_argument("--camera-width", type=int, default=0, help="Optional webcam capture width.")
    parser.add_argument("--camera-height", type=int, default=0, help="Optional webcam capture height.")
    # Webcam FPS can be unreliable from OpenCV, so this is a fallback number.
    parser.add_argument("--camera-fps", type=float, default=30.0, help="Fallback FPS used for webcam output video.")
    # The default now points to the MobileNetV3 transfer-learning model.
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Path to trained open/closed eye-state model.")
    parser.add_argument("--predictor", default=str(DEFAULT_PREDICTOR), help="Path to dlib 81-point predictor.")
    parser.add_argument("--output-video", default=str(DEFAULT_OUTPUT_VIDEO), help="Output MP4 path.")
    parser.add_argument("--output-csv", default=str(DEFAULT_OUTPUT_CSV), help="Output CSV path.")
    parser.add_argument("--sample-rate", type=float, default=5.0, help="Model prediction rate in FPS.")
    parser.add_argument("--window-sec", type=float, default=30.0, help="Sliding PERCLOS window size.")
    parser.add_argument("--update-sec", type=float, default=1.0, help="How often to update displayed PERCLOS.")
    parser.add_argument("--closed-threshold", type=float, default=0.60, help="Closed probability threshold.")
    parser.add_argument("--decision-mode", choices=["cnn", "ear", "hybrid"], default="hybrid", help="How to decide open/closed eye state.")
    parser.add_argument("--ear-threshold", type=float, default=0.20, help="Eye Aspect Ratio threshold for closed eyes.")
    parser.add_argument("--resize-scale", type=float, default=0.5, help="Resize scale for dlib detection.")
    parser.add_argument("--display-width", type=int, default=960, help="Displayed video width in output.")
    parser.add_argument("--panel-width", type=int, default=540, help="Right-side graph/status panel width.")
    parser.add_argument("--disable-temporal-smoothing", action="store_true", help="Disable filtering of isolated weak closed predictions.")
    parser.add_argument("--min-closed-samples", type=int, default=2, help="Weak closed predictions must appear this many sampled frames in a row.")
    parser.add_argument("--strong-closed-probability", type=float, default=0.90, help="Closed frame probability that bypasses temporal smoothing.")
    parser.add_argument("--disable-dark-center-check", action="store_true", help="Disable dark pupil/iris protection for open eyes.")
    parser.add_argument("--dark-center-threshold", type=float, default=0.14, help="Minimum darkness contrast used as open-eye evidence.")
    parser.add_argument("--start-sec", type=float, default=0.0, help="Optional starting timestamp for quick tests.")
    parser.add_argument("--max-sec", type=float, default=0.0, help="Optional maximum seconds to process.")
    parser.add_argument("--no-save-video", action="store_true", help="Show live output without saving an MP4.")
    parser.add_argument(
        "--save-sampled-video",
        action="store_true",
        help="Save only analyzed frames to MP4. This is much faster for high sample-rate review videos.",
    )
    parser.add_argument("--show", action="store_true", help="Show the visualization window while processing.")
    return parser.parse_args()


def eye_aspect_ratio(eye_points: np.ndarray) -> float:
    """Measure eye openness from six dlib eye landmarks."""
    # Measure the two vertical distances between upper and lower eyelid landmarks.
    vertical_1 = np.linalg.norm(eye_points[1] - eye_points[5])
    vertical_2 = np.linalg.norm(eye_points[2] - eye_points[4])
    # Measure the horizontal eye width.
    horizontal = np.linalg.norm(eye_points[0] - eye_points[3])
    if horizontal == 0:
        return 0.0
    # EAR = average vertical opening divided by horizontal width.
    # Lower value usually means more closed; higher value usually means more open.
    return float((vertical_1 + vertical_2) / (2.0 * horizontal))


def detect_named_eye_crops(
    frame: np.ndarray,
    detector: dlib.fhog_object_detector,
    predictor: dlib.shape_predictor,
    resize_scale: float,
) -> tuple[dict[str, np.ndarray | None], dict[str, float | None], str]:
    """Find the face, crop both eyes, and return each eye's EAR value."""
    working = frame
    if resize_scale != 1.0:
        # Smaller frame makes dlib detection faster.
        working = cv2.resize(frame, dsize=(0, 0), fx=resize_scale, fy=resize_scale)

    # dlib works on grayscale images.
    gray = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)
    # Detect faces in the current frame.
    faces = detector(gray, 0)
    if len(faces) == 0:
        # If no face is found, we return not_detected values instead of forcing open/closed.
        return {"left": None, "right": None}, {"left": None, "right": None}, "face_not_detected"

    # If there are multiple faces, choose the largest one as the driver.
    face = max(faces, key=lambda rect: rect.width() * rect.height())
    # Predict 81 face landmarks on the detected face.
    shape = predictor(gray, face)
    # Convert dlib's landmark object into a NumPy array of x/y points.
    points = face_utils.shape_to_np(shape)
    if points.shape[0] < 48:
        return {"left": None, "right": None}, {"left": None, "right": None}, "landmarks_failed"

    # dlib landmarks 36-41 are one eye and 42-47 are the other eye.
    left_points = points[36:42]
    right_points = points[42:48]

    return {
        # Crop each eye image using the helper imported from analyze_video_perclos_dlib81.py.
        "left": crop_eye(gray, left_points),
        "right": crop_eye(gray, right_points),
    }, {
        # EAR gives a geometry-based openness score for each eye.
        "left": eye_aspect_ratio(left_points),
        "right": eye_aspect_ratio(right_points),
    }, "detected"


def model_classes(model: keras.Model) -> list[str]:
    """Support both the current 2-class model and older 3-class experiments."""
    # model.output_shape[-1] is the number of output probabilities from the final layer.
    output_count = int(model.output_shape[-1])
    if output_count == 2:
        return BINARY_CLASSES
    if output_count == len(CLASSES):
        return CLASSES
    raise ValueError(f"Model output has {output_count} classes, but expected 2 or {len(CLASSES)}.")


def predict_single_eye(model: keras.Model, crop: np.ndarray | None, closed_threshold: float, classes: list[str]) -> tuple[str, float]:
    """Run the CNN on one eye crop and return the predicted closed score."""
    if crop is None:
        return "not_detected", 0.0

    # Find which output index represents the "closed" class.
    closed_index = classes.index("closed")
    # Convert the crop into model input shape, then add batch dimension.
    model_input = np.expand_dims(prepare_frame_for_model(crop), axis=0)
    # Run CNN inference. Output is a probability array.
    probabilities = model.predict(model_input, verbose=0)[0]
    # Extract the closed probability so later rules can use it.
    closed_probability = float(probabilities[closed_index])
    if "partially_closed" in classes:
        # Older 3-class model path: choose the highest-probability class.
        label = classes[int(np.argmax(probabilities))]
    else:
        # Current 2-class model path: compare closed probability to threshold.
        label = "closed" if closed_probability >= closed_threshold else "open"
    return label, closed_probability


def decide_eye_state(
    cnn_state: str,
    cnn_closed_probability: float,
    ear: float | None,
    closed_threshold: float,
    ear_threshold: float,
    decision_mode: str,
) -> tuple[str, float]:
    """Combine CNN and EAR into the first open/closed decision for one eye."""
    if cnn_state == "not_detected" or ear is None:
        return "not_detected", 0.0

    # EAR-only decision. This is used only if --decision-mode ear is selected.
    ear_state = "closed" if ear <= ear_threshold else "open"
    if decision_mode == "cnn":
        # CNN-only mode ignores EAR and trusts the learned model.
        return cnn_state, cnn_closed_probability
    if decision_mode == "ear":
        # EAR-only mode ignores CNN and trusts landmark geometry.
        return ear_state, 1.0 if ear_state == "closed" else 0.0

    # Hybrid rule:
    # - EAR is useful, but dlib can still report a medium EAR on fully closed
    #   eyes, so EAR alone is not reliable enough.
    # - CNN is useful, but it over-predicts closed on narrow-open eyes.
    # - The calibrated middle zone uses both signals to avoid both mistakes.
    clear_closed_ear = min(ear_threshold + 0.02, 0.22)
    clear_open_ear = max(ear_threshold + 0.10, 0.30)
    likely_open_ear = max(ear_threshold + 0.08, 0.28)
    strong_closed_probability = 0.90
    extreme_closed_probability = 0.98
    conservative_closed_probability = max(closed_threshold, 0.75)

    if ear <= clear_closed_ear:
        # Very low EAR is strong geometric evidence that the eye is closed.
        return "closed", max(cnn_closed_probability, 0.85)
    if ear >= clear_open_ear and cnn_closed_probability < extreme_closed_probability:
        # Very high EAR is usually strong open-eye evidence, but do not let it
        # override an extremely confident CNN-closed result. Some closed-eye
        # frames still get high EAR when the landmark fit is imperfect.
        return "open", min(cnn_closed_probability, 0.50)
    if cnn_closed_probability >= strong_closed_probability:
        # Very high CNN closed score can still mark closed even when EAR is imperfect.
        return "closed", cnn_closed_probability
    if ear >= likely_open_ear and cnn_closed_probability < 0.85:
        # If EAR looks open and CNN is not extremely confident, protect against false closed.
        return "open", min(cnn_closed_probability, 0.50)
    if cnn_closed_probability >= conservative_closed_probability:
        # Middle-zone fallback: require a stronger CNN closed score than the base threshold.
        return "closed", cnn_closed_probability
    # Final fallback: treat uncertain non-closed cases as open.
    return cnn_state if cnn_state == "partially_closed" else "open", min(cnn_closed_probability, 0.50)


def apply_left_eye_consistency(
    left_state: str,
    right_state: str,
    left_probability: float,
    right_probability: float,
    right_cnn_probability: float,
    right_ear: float | None,
) -> tuple[str, str, float, float]:
    """Use the left eye as a sanity check for suspicious right-eye closures."""
    if left_state != "open" or right_state != "closed":
        return left_state, right_state, left_probability, right_probability

    # The right eye stays closed only when both signals strongly support it.
    # Otherwise this is usually the known failure case: right eye is narrow-open
    # but the CNN over-predicts closed.
    right_has_strong_closed_evidence = (
        # Right eye must have both high CNN closed probability and low-ish EAR.
        right_cnn_probability >= 0.97
        and right_ear is not None
        and right_ear <= 0.26
    )
    if right_has_strong_closed_evidence:
        return left_state, right_state, left_probability, right_probability

    # Otherwise override the suspicious right-eye closed label to open.
    return left_state, "open", left_probability, min(right_probability, 0.50)


def dark_center_score(crop: np.ndarray | None) -> float:
    """Measure whether the eye crop has a darker pupil/iris-like center."""
    if crop is None or crop.size == 0:
        return 0.0

    # Resize to a stable size so the center/side regions are consistent.
    gray = cv2.resize(crop, (64, 32))
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    gray = gray.astype("float32") / 255.0

    # The pupil/iris normally appears near the middle of an open-eye crop.
    center = gray[10:22, 24:40]

    # Side regions estimate surrounding eyelid/skin brightness.
    left_side = gray[10:22, 6:18]
    right_side = gray[10:22, 46:58]
    surrounding = np.concatenate([left_side.reshape(-1), right_side.reshape(-1)])

    # Positive score means center is darker than the surrounding eye area.
    return float(np.mean(surrounding) - np.mean(center))


def apply_two_eye_strong_closed_rule(
    left_state: str,
    right_state: str,
    left_probability: float,
    right_probability: float,
    left_cnn_probability: float,
    right_cnn_probability: float,
    left_ear: float | None,
    right_ear: float | None,
    left_dark_score: float,
    right_dark_score: float,
    dark_threshold: float,
) -> tuple[str, str, float, float]:
    """Recover closed-eye frames when EAR is too high but both CNN scores agree."""
    if left_ear is None or right_ear is None:
        return left_state, right_state, left_probability, right_probability

    # Rule 3: both CNN scores strongly agree that both eyes are closed.
    both_cnn_strongly_closed = left_cnn_probability >= 0.92 and right_cnn_probability >= 0.92
    # Rule 3a: if both CNN scores are almost certain, trust closure even when
    # EAR is a little high. This handles live-camera cases where the subject
    # holds eyes closed but dlib still reports EAR around 0.30-0.32.
    both_cnn_extremely_closed = left_cnn_probability >= 0.98 and right_cnn_probability >= 0.98
    ears_not_extremely_open = max(left_ear, right_ear) <= 0.34
    if both_cnn_extremely_closed and ears_not_extremely_open:
        forced_probability = float(np.mean([left_cnn_probability, right_cnn_probability]))
        return "closed", "closed", forced_probability, forced_probability

    # Avoid forcing closed if one eye has a clearly wide-open EAR.
    eyes_not_wide_open = max(left_ear, right_ear) <= 0.31
    # Average EAR is useful because both eyes can be slightly different.
    avg_ear_closed_like = ((left_ear + right_ear) / 2.0) <= 0.29
    # Rule 4 condition check: dark-center/pupil evidence is NOT an independent
    # open-eye rule. It only blocks the narrow-EAR recovery rule below when the
    # CNN strongly says both eyes are open and the crop/geometry gives at least
    # one extra open-eye clue. This protects narrow but open eyes from being
    # forced closed only because EAR is small.
    both_cnn_strongly_open = left_cnn_probability <= 0.25 and right_cnn_probability <= 0.25
    at_least_one_dark_center = max(left_dark_score, right_dark_score) >= (dark_threshold * 0.70)
    at_least_one_eye_not_tiny = max(left_ear, right_ear) >= 0.27
    open_evidence_blocks_narrow_rule = (
        both_cnn_strongly_open
        and (at_least_one_dark_center or at_least_one_eye_not_tiny)
    )

    both_ears_narrow = max(left_ear, right_ear) <= 0.295 and ((left_ear + right_ear) / 2.0) <= 0.29
    if both_ears_narrow:
        if open_evidence_blocks_narrow_rule:
            return left_state, right_state, left_probability, right_probability
        # Force a closed result because both eyes are narrow together.
        forced_probability = max(float(np.mean([left_cnn_probability, right_cnn_probability])), 0.85)
        return "closed", "closed", forced_probability, forced_probability

    if both_cnn_strongly_closed and eyes_not_wide_open and avg_ear_closed_like:
        # Force a closed result because both CNN and EAR agree enough.
        forced_probability = float(np.mean([left_cnn_probability, right_cnn_probability]))
        return "closed", "closed", forced_probability, forced_probability

    return left_state, right_state, left_probability, right_probability


def combine_eye_states(left_state: str, right_state: str, left_prob: float, right_prob: float, threshold: float) -> tuple[str, float]:
    """Convert left/right eye states into the final frame-level state."""
    # Keep only valid eye states. not_detected is ignored for PERCLOS.
    valid = [(left_state, left_prob), (right_state, right_prob)]
    valid = [item for item in valid if item[0] in {"open", "partially_closed", "closed"}]
    if not valid:
        return "not_detected", 0.0

    # Average left/right closed probability into one frame-level score.
    avg_prob = float(np.mean([item[1] for item in valid]))
    states = [item[0] for item in valid]
    # Count the full frame as closed only when every detected eye is closed.
    # If one eye is open and the other is predicted closed, treat the frame as
    # open so one bad eye crop does not inflate PERCLOS.
    if all(state == "closed" for state in states) and avg_prob >= threshold:
        return "closed", avg_prob
    if any(state == "open" for state in states):
        return "open", min(avg_prob, threshold - 0.01)
    if any(item[0] == "partially_closed" for item in valid):
        return "partially_closed", avg_prob
    return "open", avg_prob


def apply_temporal_smoothing(
    frame_state: str,
    frame_probability: float,
    recent_raw_states: deque[str],
    min_closed_samples: int,
    strong_closed_probability: float,
) -> tuple[str, float]:
    """Filter isolated weak closed predictions before they enter PERCLOS.

    This protects live webcam mode from flickering false-closed predictions when
    the eyes are actually open. It does not block strong closed evidence, and it
    still counts closure once closed predictions persist across sampled frames.
    """
    if frame_state != "closed":
        return frame_state, frame_probability

    # Very strong closed evidence is trusted immediately.
    if frame_probability >= strong_closed_probability:
        return frame_state, frame_probability

    # Weak closed evidence must repeat for several sampled frames. This reduces
    # isolated false-closed labels without changing the CNN model itself.
    closed_streak = 0
    for state in reversed(recent_raw_states):
        if state != "closed":
            break
        closed_streak += 1

    if closed_streak >= min_closed_samples:
        return frame_state, frame_probability

    return "open", min(frame_probability, 0.50)


def calculate_perclos(recent_predictions: deque[dict[str, float | str]]) -> tuple[float, int, int, int]:
    """Calculate PERCLOS from only valid open/closed predictions in the window."""
    valid = [item for item in recent_predictions if item["state"] in {"open", "partially_closed", "closed"}]
    closed_count = sum(item["state"] == "closed" for item in valid)
    valid_count = len(valid)
    invalid_count = len(recent_predictions) - valid_count
    perclos = closed_count / valid_count if valid_count else 0.0
    return perclos, closed_count, valid_count, invalid_count


def window_is_ready(recent_predictions: deque[dict[str, float | str]], window_sec: float) -> bool:
    """Wait until the sliding window contains about window_sec seconds of data."""
    if len(recent_predictions) < 2:
        return False
    window_span = float(recent_predictions[-1]["timestamp"]) - float(recent_predictions[0]["timestamp"])
    return window_span >= window_sec - 1.0


def draw_text_block(canvas: np.ndarray, lines: list[tuple[str, tuple[int, int, int]]], origin: tuple[int, int], line_height: int = 24) -> None:
    x, y = origin
    for index, (text, color) in enumerate(lines):
        cv2.putText(canvas, text, (x, y + index * line_height), cv2.FONT_HERSHEY_SIMPLEX, 0.56, color, 2, cv2.LINE_AA)


def draw_graph(panel: np.ndarray, history: list[tuple[float, float]], origin: tuple[int, int], size: tuple[int, int]) -> None:
    x, y = origin
    width, height = size
    cv2.rectangle(panel, (x, y), (x + width, y + height), (70, 70, 70), 1)
    cv2.putText(panel, "PERCLOS Trend", (x, y - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (230, 230, 230), 2)

    for ratio, label in [(0.0, "0%"), (0.5, "50%"), (1.0, "100%")]:
        yy = int(y + height - ratio * height)
        cv2.line(panel, (x, yy), (x + width, yy), (45, 45, 45), 1)
        cv2.putText(panel, label, (x + width + 8, yy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1)

    if len(history) < 2:
        return

    points = history[-max(2, width):]
    graph_points = []
    for index, (_, perclos) in enumerate(points):
        px = x + int(index * width / max(1, len(points) - 1))
        py = y + height - int(np.clip(perclos, 0.0, 1.0) * height)
        graph_points.append((px, py))

    for point_a, point_b in zip(graph_points, graph_points[1:]):
        cv2.line(panel, point_a, point_b, (0, 220, 255), 2)


def render_eye_crop(crop: np.ndarray | None, label: str, probability: float, size: tuple[int, int]) -> np.ndarray:
    width, height = size
    tile = np.full((height, width, 3), (18, 22, 26), dtype=np.uint8)
    color = (
        (80, 220, 120)
        if label == "open"
        else (0, 220, 255)
        if label == "partially_closed"
        else (80, 80, 255)
        if label == "closed"
        else (80, 190, 255)
    )

    if crop is not None:
        crop_display = cv2.resize(crop, (width, height - 38))
        if crop_display.ndim == 2:
            crop_display = cv2.cvtColor(crop_display, cv2.COLOR_GRAY2BGR)
        tile[: height - 38, :] = crop_display

    cv2.rectangle(tile, (0, 0), (width - 1, height - 1), color, 2)
    cv2.putText(tile, f"{label} {probability:.2f}", (10, height - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2, cv2.LINE_AA)
    return tile


def format_ear(ear: float | None) -> str:
    return "n/a" if ear is None else f"{ear:.2f}"


def compose_frame(
    frame: np.ndarray,
    left_crop: np.ndarray | None,
    right_crop: np.ndarray | None,
    left_state: str,
    right_state: str,
    left_probability: float,
    right_probability: float,
    left_cnn_probability: float,
    right_cnn_probability: float,
    left_ear: float | None,
    right_ear: float | None,
    left_dark_score: float,
    right_dark_score: float,
    frame_state: str,
    frame_probability: float,
    perclos: float,
    closed_count: int,
    valid_count: int,
    invalid_count: int,
    calculation_status: str,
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
        "partially_closed": (0, 220, 255),
        "closed": (80, 80, 255),
        "not_detected": (80, 190, 255),
        "waiting": (180, 180, 180),
    }
    state_color = state_colors.get(frame_state, (230, 230, 230))
    drowsiness = drowsiness_label(perclos) if calculation_status == "ok" else calculation_status

    cv2.rectangle(video, (20, 20), (display_width - 20, 150), (0, 0, 0), -1)
    cv2.putText(video, f"Frame State: {frame_state}", (38, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, state_color, 2)
    cv2.putText(video, f"Frame Closed Probability: {frame_probability:.2f}", (38, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (245, 245, 245), 2)
    cv2.putText(video, f"PERCLOS: {perclos * 100:.2f}% ({drowsiness})", (38, 132), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 220, 255), 2)

    draw_text_block(
        panel,
        [
            ("Real-Time PERCLOS", (255, 255, 255)),
            (f"Time: {timestamp_sec:.1f}s", (220, 220, 220)),
            ("Window: last 30s", (220, 220, 220)),
            (f"Left Eye: {left_state} H:{left_probability:.2f} C:{left_cnn_probability:.2f} E:{format_ear(left_ear)} D:{left_dark_score:.2f}", state_colors.get(left_state, (220, 220, 220))),
            (f"Right Eye: {right_state} H:{right_probability:.2f} C:{right_cnn_probability:.2f} E:{format_ear(right_ear)} D:{right_dark_score:.2f}", state_colors.get(right_state, (220, 220, 220))),
            (f"Frame State: {frame_state}", state_color),
            (f"Closed / Valid: {closed_count}/{valid_count}", (220, 220, 220)),
            (f"Invalid Frames: {invalid_count}", (220, 220, 220)),
            (f"PERCLOS: {perclos * 100:.2f}%", (0, 220, 255)),
            (f"Drowsiness: {drowsiness}", state_color),
        ],
        (28, 36),
        line_height=24,
    )

    # Keep the eye previews and graph inside the panel even when the output
    # video is rendered at a smaller height.
    eye_y = 304
    eye_w = (panel_width - 72) // 2
    eye_h = 96
    panel[eye_y : eye_y + eye_h, 28 : 28 + eye_w] = render_eye_crop(left_crop, left_state, left_probability, (eye_w, eye_h))
    panel[eye_y : eye_y + eye_h, 44 + eye_w : 44 + 2 * eye_w] = render_eye_crop(right_crop, right_state, right_probability, (eye_w, eye_h))
    cv2.putText(panel, "Left Eye Crop", (28, eye_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)
    cv2.putText(panel, "Right Eye Crop", (44 + eye_w, eye_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)

    graph_y = eye_y + eye_h + 52
    graph_height = max(60, display_height - graph_y - 36)
    draw_graph(panel, history, (32, graph_y), (panel_width - 90, graph_height))
    return np.hstack([video, panel])


def main() -> None:
    """Run the complete PERCLOS pipeline on either a saved video or live webcam.

    This is the best function to review for the live-camera change. The first
    part decides the input source. The middle part runs the same eye model/rules
    for both video and webcam. The final part writes the MP4/CSV and displays
    the live window.
    """
    args = parse_args()
    # camera_mode is the switch that separates live mode from video-file mode.
    # If the user runs --camera-index 0, camera_mode becomes True.
    # If the user does not pass --camera-index, the default -1 keeps video mode.
    camera_mode = args.camera_index >= 0
    # Convert text paths from argparse into Path objects so existence checks and
    # output-folder creation are easier and safer.
    video_path = Path(args.video)
    model_path = Path(args.model)
    predictor_path = Path(args.predictor)
    output_video_path = Path(args.output_video)
    output_csv_path = Path(args.output_csv)

    # In camera mode there is no input video file to validate because frames
    # come from the webcam. In video mode, the file must exist before starting.
    if not camera_mode and not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    # The model must exist in both modes. The current default is MobileNetV3.
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    # The dlib predictor must exist in both modes because both modes use the
    # same face-landmark eye crop method.
    if not predictor_path.exists():
        raise FileNotFoundError(f"dlib predictor not found: {predictor_path}")

    # Load the trained open/closed model. With the current project setup this is
    # models/eye_state_mobilenetv3.keras unless the user passes --model.
    model = keras.models.load_model(model_path)
    # Read class names from the model output shape so older 2-class/3-class
    # experiments can still be tested without rewriting prediction code.
    classes = model_classes(model)
    # dlib detector finds the face rectangle.
    detector = dlib.get_frontal_face_detector()
    # dlib predictor finds the 81 landmarks inside the detected face rectangle.
    predictor = dlib.shape_predictor(str(predictor_path))

    if camera_mode:
        # Live webcam path:
        # cv2.VideoCapture(args.camera_index) opens the physical camera instead
        # of reading an MP4. CAP_DSHOW is a Windows backend that usually starts
        # webcams faster and avoids some camera-freezing issues.
        cap = cv2.VideoCapture(args.camera_index, cv2.CAP_DSHOW)
        # If the user requested a webcam width, ask the camera to use it.
        if args.camera_width > 0:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.camera_width)
        # If the user requested a webcam height, ask the camera to use it.
        if args.camera_height > 0:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.camera_height)
    else:
        # Recorded-video path:
        # This uses the file path exactly like the earlier non-live version.
        cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        source_name = f"camera index {args.camera_index}" if camera_mode else str(video_path)
        raise RuntimeError(f"Could not open input source: {source_name}")

    # For video files, FPS comes from the file metadata.
    # For webcams, OpenCV can report 0 or an unstable FPS, so camera_fps is used
    # as a fallback to keep sampling and output video timing reasonable.
    fps = cap.get(cv2.CAP_PROP_FPS) or args.camera_fps
    if camera_mode and fps <= 1:
        fps = args.camera_fps
    # Capture size is used to scale the display output.
    source_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    source_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    # The left video panel is resized to display_width while preserving aspect ratio.
    output_height = int(source_height * (args.display_width / source_width))
    # Final output frame = left video area + right information panel.
    output_size = (args.display_width + args.panel_width, output_height)

    # In live mode, --show is turned on automatically because a webcam monitor
    # is useful only if the user can see the result while it is running.
    show_window = args.show or camera_mode

    # Create output folders before trying to save CSV/MP4 files.
    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    if not args.no_save_video:
        # MP4 writer is used for recorded proof/demo output.
        # In live testing, --no-save-video can disable this to run faster.
        # When --save-sampled-video is enabled, the file contains only frames
        # that were actually analyzed by dlib/CNN. This makes high-FPS review
        # videos much faster to create and much smaller than full 30-FPS output.
        writer_fps = args.sample_rate if args.save_sampled_video else fps
        writer = cv2.VideoWriter(str(output_video_path), cv2.VideoWriter_fourcc(*"mp4v"), writer_fps, output_size)

    # Convert desired ML sample rate into frame interval.
    # Example: fps=30 and sample-rate=5 means analyze every 6th frame.
    sample_every_frames = max(1, round(fps / args.sample_rate))
    # Convert PERCLOS update interval into frame interval.
    update_every_frames = max(1, round(fps * args.update_sec))
    # recent_predictions stores only samples inside the sliding PERCLOS window.
    recent_predictions: deque[dict[str, float | str]] = deque()
    # recent_raw_frame_states supports temporal smoothing for live webcam flicker.
    recent_raw_frame_states: deque[str] = deque(maxlen=max(1, args.min_closed_samples))
    # perclos_history is drawn as the yellow graph on the right panel.
    perclos_history: list[tuple[float, float]] = []
    # rows are saved into the output CSV for later review.
    rows: list[dict[str, float | int | str]] = []

    # start-sec only applies to video files. Live camera always starts at current time.
    start_frame = 0 if camera_mode else max(0, round(args.start_sec * fps))
    if start_frame and not camera_mode:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    frame_index = start_frame
    # Webcam timestamps should use real elapsed time, not frame index / FPS,
    # because live camera FPS can fluctuate. Video files can safely use frame
    # number / fps because the file timing is fixed.
    live_start_time = time.perf_counter()
    left_crop = None
    right_crop = None
    left_state = "waiting"
    right_state = "waiting"
    left_probability = 0.0
    right_probability = 0.0
    left_cnn_probability = 0.0
    right_cnn_probability = 0.0
    left_ear = None
    right_ear = None
    left_dark_score = 0.0
    right_dark_score = 0.0
    frame_state = "waiting"
    frame_probability = 0.0
    raw_frame_state = "waiting"
    raw_frame_probability = 0.0
    current_perclos = 0.0
    closed_count = 0
    valid_count = 0
    invalid_count = 0
    calculation_status = "warming_up"

    while True:
        # cap.read() returns one frame from either the webcam or the video file.
        ok, frame = cap.read()
        if not ok:
            break

        # Use wall-clock time for webcam and file timestamp for recorded video.
        timestamp_sec = time.perf_counter() - live_start_time if camera_mode else frame_index / fps
        # In video mode, max-sec is counted from start-sec. In webcam mode,
        # max-sec is counted from the moment the live run started.
        stop_time = args.max_sec if camera_mode else args.start_sec + args.max_sec
        if args.max_sec > 0 and timestamp_sec >= stop_time:
            break

        # Run the expensive dlib/CNN prediction only at sample-rate FPS.
        # The output video still writes every frame, but the labels update only
        # on sampled frames to keep processing speed reasonable on CPU.
        if frame_index % sample_every_frames == 0:
            # This is where both video and webcam become the same pipeline:
            # each frame is processed by dlib, cropped into two eyes, and then
            # classified by the MobileNetV3 eye-state model.
            crops, ears, reason = detect_named_eye_crops(frame, detector, predictor, args.resize_scale)
            # Save left/right crops so they can be displayed in the right panel.
            left_crop = crops["left"]
            right_crop = crops["right"]
            # Save left/right EAR values for the hybrid decision rules.
            left_ear = ears["left"]
            right_ear = ears["right"]
            # MobileNetV3 prediction step. The model outputs closed probability
            # for each eye crop; low C means open, high C means closed.
            left_cnn_state, left_cnn_probability = predict_single_eye(model, left_crop, args.closed_threshold, classes)
            right_cnn_state, right_cnn_probability = predict_single_eye(model, right_crop, args.closed_threshold, classes)
            # Dark-center scores are only used as a safety check inside Rule 4.
            # They do not directly change open/closed labels.
            if args.disable_dark_center_check:
                left_dark_score = 0.0
                right_dark_score = 0.0
            else:
                left_dark_score = dark_center_score(left_crop)
                right_dark_score = dark_center_score(right_crop)
            # Rule 1: classify each eye using CNN probability plus EAR geometry.
            left_state, left_probability = decide_eye_state(
                left_cnn_state,
                left_cnn_probability,
                left_ear,
                args.closed_threshold,
                args.ear_threshold,
                args.decision_mode,
            )
            right_state, right_probability = decide_eye_state(
                right_cnn_state,
                right_cnn_probability,
                right_ear,
                args.closed_threshold,
                args.ear_threshold,
                args.decision_mode,
            )
            # Rule 2: fix common right-eye false-closed errors when the left eye
            # is open and the right eye does not have strong closed evidence.
            left_state, right_state, left_probability, right_probability = apply_left_eye_consistency(
                left_state,
                right_state,
                left_probability,
                right_probability,
                right_cnn_probability,
                right_ear,
            )
            # Rules 3 and 4: recover true closed frames when both eyes strongly
            # support closure or both EAR values are narrow together.
            left_state, right_state, left_probability, right_probability = apply_two_eye_strong_closed_rule(
                left_state,
                right_state,
                left_probability,
                right_probability,
                left_cnn_probability,
                right_cnn_probability,
                left_ear,
                right_ear,
                left_dark_score,
                right_dark_score,
                args.dark_center_threshold,
            )
            frame_state, frame_probability = combine_eye_states(
                left_state,
                right_state,
                left_probability,
                right_probability,
                args.closed_threshold,
            )
            # Keep raw frame state before temporal smoothing for debugging and CSV review.
            raw_frame_state = frame_state
            raw_frame_probability = frame_probability
            recent_raw_frame_states.append(raw_frame_state)

            if not args.disable_temporal_smoothing:
                # Temporal smoothing filters isolated weak closed predictions.
                # This mainly helps live webcam mode where open eyes can flicker
                # to closed for one sampled frame because of lighting/crop noise.
                frame_state, frame_probability = apply_temporal_smoothing(
                    frame_state,
                    frame_probability,
                    recent_raw_frame_states,
                    args.min_closed_samples,
                    args.strong_closed_probability,
                )
            recent_predictions.append(
                {
                    "timestamp": timestamp_sec,
                    "state": frame_state,
                    "closed_probability": frame_probability,
                    "raw_state": raw_frame_state,
                    "raw_closed_probability": raw_frame_probability,
                    "left_state": left_state,
                    "right_state": right_state,
                    "left_ear": left_ear,
                    "right_ear": right_ear,
                    "left_dark_score": left_dark_score,
                    "right_dark_score": right_dark_score,
                    "reason": reason,
                }
            )

        # Keep only the last N seconds for the sliding PERCLOS calculation.
        while recent_predictions and float(recent_predictions[0]["timestamp"]) < timestamp_sec - args.window_sec:
            recent_predictions.popleft()

        if frame_index % update_every_frames == 0:
            # PERCLOS updates once per update-sec using the current sliding window.
            window_ready = window_is_ready(recent_predictions, args.window_sec)
            if window_ready:
                current_perclos, closed_count, valid_count, invalid_count = calculate_perclos(recent_predictions)
                calculation_status = "ok" if valid_count else "insufficient_data"
            else:
                _, closed_count, valid_count, invalid_count = calculate_perclos(recent_predictions)
                calculation_status = "warming_up"

            perclos_history.append((timestamp_sec, current_perclos))
            rows.append(
                {
                    "timestamp_sec": round(timestamp_sec, 2),
                    "calculation_status": calculation_status,
                    "left_state": left_state,
                    "right_state": right_state,
                    "frame_state": frame_state,
                    "raw_frame_state": raw_frame_state,
                    "left_closed_probability": round(left_probability, 4),
                    "right_closed_probability": round(right_probability, 4),
                    "left_cnn_closed_probability": round(left_cnn_probability, 4),
                    "right_cnn_closed_probability": round(right_cnn_probability, 4),
                    "left_ear": "" if left_ear is None else round(left_ear, 4),
                    "right_ear": "" if right_ear is None else round(right_ear, 4),
                    "left_dark_score": round(left_dark_score, 4),
                    "right_dark_score": round(right_dark_score, 4),
                    "frame_closed_probability": round(frame_probability, 4),
                    "raw_frame_closed_probability": round(raw_frame_probability, 4),
                    "closed_count": closed_count,
                    "valid_count": valid_count,
                    "invalid_count": invalid_count,
                    "perclos": round(current_perclos, 4),
                    "perclos_percent": round(current_perclos * 100, 2),
                    "drowsiness": drowsiness_label(current_perclos) if calculation_status == "ok" else calculation_status,
                }
            )

        # Render the annotated frame: original video, eye crops, PERCLOS number,
        # and the trend graph on the right side.
        output_frame = compose_frame(
            frame,
            left_crop,
            right_crop,
            left_state,
            right_state,
            left_probability,
            right_probability,
            left_cnn_probability,
            right_cnn_probability,
            left_ear,
            right_ear,
            left_dark_score,
            right_dark_score,
            frame_state,
            frame_probability,
            current_perclos,
            closed_count,
            valid_count,
            invalid_count,
            calculation_status,
            timestamp_sec,
            perclos_history,
            args.display_width,
            args.panel_width,
        )
        should_write_frame = writer is not None and (not args.save_sampled_video or frame_index % sample_every_frames == 0)
        if should_write_frame:
            writer.write(output_frame)

        if show_window:
            cv2.imshow("Real-Time PERCLOS Monitor", output_frame)
            # Press q in the display window to stop live camera mode or preview mode.
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        frame_index += 1

    cap.release()
    if writer is not None:
        writer.release()
    if show_window:
        cv2.destroyAllWindows()

    with output_csv_path.open("w", newline="", encoding="utf-8") as file:
        writer_csv = csv.DictWriter(
            file,
            fieldnames=[
                "timestamp_sec",
                "calculation_status",
                "left_state",
                "right_state",
                "frame_state",
                "raw_frame_state",
                "left_closed_probability",
                "right_closed_probability",
                "left_cnn_closed_probability",
                "right_cnn_closed_probability",
                "left_ear",
                "right_ear",
                "left_dark_score",
                "right_dark_score",
                "frame_closed_probability",
                "raw_frame_closed_probability",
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

    if writer is not None:
        print(f"Saved visualization video to {output_video_path}")
    else:
        print("Video saving disabled by --no-save-video")
    print(f"Saved sliding-window PERCLOS CSV to {output_csv_path}")


if __name__ == "__main__":
    main()
