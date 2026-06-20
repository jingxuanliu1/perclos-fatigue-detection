from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from tensorflow import keras

from perclos_utils import CLASSES, load_image_for_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "eye_state_mobilenetv3.keras"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict whether one eye image is open or closed.")
    parser.add_argument("--image", required=True, help="Path to the image to classify.")
    parser.add_argument("--model", default=str(MODEL_PATH), help="Path to trained .keras model.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_path = Path(args.image)
    model_path = Path(args.model)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}. Run train_eye_state_transfer.py first.")

    model = keras.models.load_model(model_path)
    image = np.expand_dims(load_image_for_model(image_path), axis=0)
    probabilities = model.predict(image, verbose=0)[0]

    best_index = int(np.argmax(probabilities))
    best_label = CLASSES[best_index]
    best_confidence = float(probabilities[best_index])

    print(f"Prediction: {best_label}")
    print(f"Confidence: {best_confidence:.2%}")
    print()
    print("All class scores:")
    for label, score in zip(CLASSES, probabilities):
        print(f"  {label}: {float(score):.2%}")


if __name__ == "__main__":
    main()
