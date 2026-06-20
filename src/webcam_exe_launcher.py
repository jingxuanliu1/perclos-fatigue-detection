from __future__ import annotations

"""Double-click launcher for the live webcam PERCLOS demo.

This file is intentionally small. The real model logic still lives in
realtime_perclos_demo_eyes.py. This launcher only supplies the command-line
arguments that make sense for a packaged Windows .exe:

1. choose the built-in webcam or an external camera,
2. load the bundled MobileNetV3 eye model,
3. load the bundled dlib 81-point landmark predictor,
4. show the real-time visualization window,
5. save only a small CSV log instead of a large MP4 video.
"""

import argparse
import sys
from pathlib import Path

import cv2

from realtime_perclos_demo_eyes import main


def parse_launcher_args() -> argparse.Namespace:
    """Read only the options that belong to this .exe launcher.

    The main PERCLOS script already has many command-line options. For the .exe,
    the most important one is camera selection. A built-in webcam is usually
    camera 0. An external USB camera is often camera 1 or camera 2.
    """
    parser = argparse.ArgumentParser(description="Launch the live PERCLOS webcam demo.")
    parser.add_argument("--camera-index", type=int, default=None, help="Camera number to use. Usually 0, 1, or 2.")
    parser.add_argument("--list-cameras", action="store_true", help="Print detected camera indexes and exit.")
    parser.add_argument("--camera-width", type=int, default=0, help="Optional camera capture width.")
    parser.add_argument("--camera-height", type=int, default=0, help="Optional camera capture height.")
    return parser.parse_args()


def bundled_path(relative_path: str) -> Path:
    """Return a file path that works both in Python and inside PyInstaller.

    When the program is packaged as an .exe, PyInstaller extracts bundled files
    into sys._MEIPASS. When running normally in VS Code, that variable does not
    exist, so we fall back to the research project folder.
    """
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS) / relative_path
    return Path(__file__).resolve().parents[1] / relative_path


def output_folder() -> Path:
    """Choose where the webcam CSV result should be written.

    In the packaged .exe, write next to the .exe so the user can find the CSV.
    In VS Code, write into the normal project models folder.
    """
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1] / "models"


def find_available_cameras(max_index: int = 5) -> list[int]:
    """Try camera indexes and return the ones OpenCV can open.

    This is a convenience helper for external cameras. It does not guarantee
    image quality; it only checks whether Windows/OpenCV can open the device.
    """
    available = []
    for index in range(max_index + 1):
        capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        opened = capture.isOpened()
        if opened:
            available.append(index)
        capture.release()
    return available


def choose_camera_index(requested_index: int | None) -> int:
    """Select the camera index for the live demo.

    If the user passes --camera-index, use it directly. Otherwise, when the .exe
    is double-clicked, show detected cameras and let the user type a number.
    Pressing Enter keeps the default camera 0.
    """
    if requested_index is not None:
        return requested_index

    available = find_available_cameras()
    if available:
        print(f"Detected camera indexes: {', '.join(str(i) for i in available)}")
    else:
        print("No camera was detected during quick scan. Trying camera 0 anyway.")

    try:
        typed = input("Enter camera index to use, or press Enter for 0: ").strip()
    except EOFError:
        typed = ""

    if not typed:
        return 0
    try:
        return int(typed)
    except ValueError:
        print("Invalid camera index. Using camera 0.")
        return 0


if __name__ == "__main__":
    launcher_args = parse_launcher_args()
    if launcher_args.list_cameras:
        cameras = find_available_cameras()
        if cameras:
            print("Detected camera indexes:", ", ".join(str(i) for i in cameras))
        else:
            print("No cameras detected.")
        raise SystemExit(0)

    camera_index = choose_camera_index(launcher_args.camera_index)
    model_path = bundled_path("models/eye_state_mobilenetv3.keras")
    predictor_path = bundled_path("reference/shape_predictor_81_face_landmarks.dat")
    csv_path = output_folder() / "live_webcam_perclos.csv"

    sys.argv = [
        sys.argv[0],
        "--camera-index",
        str(camera_index),
        "--camera-width",
        str(launcher_args.camera_width),
        "--camera-height",
        str(launcher_args.camera_height),
        "--model",
        str(model_path),
        "--predictor",
        str(predictor_path),
        "--output-csv",
        str(csv_path),
        "--sample-rate",
        "3",
        "--window-sec",
        "30",
        "--update-sec",
        "1",
        "--closed-threshold",
        "0.60",
        "--resize-scale",
        "0.5",
        "--decision-mode",
        "hybrid",
        "--ear-threshold",
        "0.20",
        "--no-save-video",
    ]
    main()
