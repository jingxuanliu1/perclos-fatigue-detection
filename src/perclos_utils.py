from __future__ import annotations

"""Shared utilities for the PERCLOS project.

This module does not train the model or process a video by itself. Its role is
to keep shared settings and helper functions in one place so the training code
and video demo use the same image size, labels, and PERCLOS logic.

Main connections:
- train_eye_state_cnn.py uses iter_labeled_images() to load the dataset.
- realtime_perclos_demo_eyes.py uses prepare_frame_for_model() and
  drowsiness_label() while analyzing a video.
"""

from pathlib import Path
from typing import Iterable

import numpy as np
from tensorflow import keras


# Every eye crop is resized to this shape before entering the CNN.
# The order here is (width, height), but Keras often uses (height, width).
IMAGE_SIZE = (64, 32)

# These folder names are also the class labels used by the CNN.
# data/raw/open -> class 0, data/raw/closed -> class 1.
CLASSES = ["open", "closed"]

# The dataset loader will accept any image file matching these extensions.
SUPPORTED_IMAGE_TYPES = ["*.png", "*.jpg", "*.jpeg", "*.bmp", "*.webp"]


def ensure_dataset_folders(root: Path) -> None:
    """Create the expected training folders if they do not exist yet."""
    for label in CLASSES:
        # Example: if root is data/raw, this creates data/raw/open and data/raw/closed.
        (root / label).mkdir(parents=True, exist_ok=True)


def load_image_for_model(image_path: Path) -> np.ndarray:
    """Load one eye image and convert it into CNN input format."""
    # Read image from disk, convert to grayscale, and resize to CNN input size.
    image = keras.utils.load_img(
        image_path,
        color_mode="grayscale",
        target_size=(IMAGE_SIZE[1], IMAGE_SIZE[0]),
    )
    # Convert PIL image into a numeric array with shape (height, width, channels).
    array = keras.utils.img_to_array(image)
    # Convert pixel values from 0-255 into 0-1 so the CNN trains more stably.
    return array.astype("float32") / 255.0


def prepare_frame_for_model(frame: np.ndarray) -> np.ndarray:
    """Convert one video frame or eye crop into CNN input format."""
    if frame.ndim == 2:
        # Grayscale crops are 2D, so add a channel dimension for Keras.
        frame = np.expand_dims(frame, axis=-1)
    # Convert NumPy image to PIL, force grayscale, then resize to 64x32.
    image = keras.utils.array_to_img(frame).convert("L")
    image = image.resize(IMAGE_SIZE)
    array = keras.utils.img_to_array(image)
    return array.astype("float32") / 255.0


def crop_region(
    frame: np.ndarray,
    x1_ratio: float,
    y1_ratio: float,
    x2_ratio: float,
    y2_ratio: float,
) -> np.ndarray:
    """Crop a frame using percentage coordinates.

    The ratios are values from 0.0 to 1.0. For example, x1_ratio=0.20
    means start the crop at 20% of the frame width.
    """
    # Get original frame size so percentage coordinates can become pixel values.
    height, width = frame.shape[:2]
    x1 = int(width * x1_ratio)
    x2 = int(width * x2_ratio)
    y1 = int(height * y1_ratio)
    y2 = int(height * y2_ratio)
    # Return only the selected rectangle from the frame.
    return frame[y1:y2, x1:x2]


def center_eye_region(
    frame: np.ndarray,
    x1_ratio: float = 0.20,
    y1_ratio: float = 0.20,
    x2_ratio: float = 0.80,
    y2_ratio: float = 0.55,
) -> np.ndarray:
    """Simple baseline crop for videos where the driver's face is centered.

    This does not detect eyes automatically. It takes the upper-middle part of
    the frame, which is useful for a first prototype when videos are consistent.
    """
    return crop_region(frame, x1_ratio, y1_ratio, x2_ratio, y2_ratio)


def iter_labeled_images(data_root: Path) -> Iterable[tuple[np.ndarray, int]]:
    """Read data/raw/open and data/raw/closed into image arrays and labels."""
    for class_index, label in enumerate(CLASSES):
        # class_index becomes the numeric target label used for CNN training.
        folder = data_root / label
        for image_type in SUPPORTED_IMAGE_TYPES:
            for image_path in sorted(folder.glob(image_type)):
                # Yield lets training load images one by one without building a manual list here.
                yield load_image_for_model(image_path), class_index


def perclos_from_states(states: list[str]) -> float:
    """Calculate PERCLOS as closed samples divided by valid samples."""
    if not states:
        return 0.0
    # Count only the samples whose final state is exactly "closed".
    closed_count = sum(state == "closed" for state in states)
    return closed_count / len(states)


def drowsiness_label(perclos: float) -> str:
    """Convert the PERCLOS number into a simple severity label for display."""
    if perclos >= 0.40:
        return "severe"
    if perclos >= 0.20:
        return "moderate"
    return "minor"
