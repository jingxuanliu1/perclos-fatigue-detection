from __future__ import annotations

"""Train a transfer-learning eye-state classifier with MobileNetV3.

This file is an alternative to train_eye_state_cnn.py. The older file trains a
small CNN from scratch. This file reuses MobileNetV3Small, a CNN that already
learned general visual features from a large image dataset, then adapts it to
our open/closed eye task.

Project interaction:
data/raw/open + data/raw/closed -> this file -> models/eye_state_mobilenetv3.keras
-> realtime_perclos_demo_eyes.py.

The saved model is plug-compatible with the current realtime demo because it
still accepts the same 64x32 grayscale eye crop as input.
"""

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from perclos_utils import CLASSES, IMAGE_SIZE, iter_labeled_images


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "raw"
MODEL_DIR = PROJECT_ROOT / "models"
TRANSFER_MODEL_PATH = MODEL_DIR / "eye_state_mobilenetv3.keras"

# MobileNetV3 review map:
# 1. load_dataset() reads data/raw/open and data/raw/closed.
# 2. make_training_dataset() adds augmentation and batching.
# 3. build_transfer_model() builds the new MobileNetV3-based classifier.
# 4. fine_tune_model() unfreezes the last MobileNet layers for extra learning.
# 5. main() trains, evaluates, prints metrics, and saves the .keras model.
#
# MobileNetV3 works better with a more square image than our 64x32 eye crop.
# The model below resizes internally, so realtime_perclos_demo_eyes.py can keep
# sending the same 64x32 grayscale crop format as before.
MOBILENET_INPUT_SIZE = (96, 96)


def augment_image(image: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    """Apply camera-like changes so the model handles real videos better."""
    # Driver videos can be dark, bright, compressed, and slightly blurry. These
    # random changes teach the model not to memorize only one lighting condition.
    image = tf.image.random_brightness(image, max_delta=0.18)
    image = tf.image.random_contrast(image, lower=0.70, upper=1.35)

    # Add small sensor/compression noise.
    noise = tf.random.normal(shape=tf.shape(image), mean=0.0, stddev=0.030)
    image = image + noise

    # Random blur makes the model less fragile when eye crops are soft.
    should_blur = tf.random.uniform(()) < 0.20
    blurred = tf.nn.avg_pool2d(
        tf.expand_dims(image, axis=0),
        ksize=3,
        strides=1,
        padding="SAME",
    )[0]
    image = tf.cond(should_blur, lambda: blurred, lambda: image)

    return tf.clip_by_value(image, 0.0, 1.0), label


def make_training_dataset(x_train: np.ndarray, y_train: np.ndarray, batch_size: int) -> tf.data.Dataset:
    """Create the TensorFlow input pipeline used during training."""
    dataset = tf.data.Dataset.from_tensor_slices((x_train, y_train))
    dataset = dataset.shuffle(buffer_size=len(x_train), reshuffle_each_iteration=True)
    dataset = dataset.map(augment_image, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(batch_size)
    return dataset.prefetch(tf.data.AUTOTUNE)


def compute_class_weights(y_train: np.ndarray) -> dict[int, float]:
    """Balance open/closed classes if one folder has fewer images."""
    counts = np.bincount(y_train, minlength=len(CLASSES))
    total = int(np.sum(counts))
    weights: dict[int, float] = {}
    for class_index, count in enumerate(counts):
        if count > 0:
            weights[class_index] = total / (len(CLASSES) * int(count))
    return weights


def load_dataset() -> tuple[np.ndarray, np.ndarray]:
    """Load the open/closed eye crop dataset from data/raw."""
    samples = list(iter_labeled_images(DATA_ROOT))
    if not samples:
        raise RuntimeError("No dataset found. Put eye images into data/raw/open and data/raw/closed.")
    x, y = zip(*samples)
    return np.stack(x), np.array(y, dtype="int64")


def build_transfer_model(weights: str | None) -> tuple[keras.Model, keras.Model]:
    """Build the new transfer-learning model used by the video/webcam demo.

    This function is the main place to review for the new model. It keeps the
    old project input shape, converts it into a MobileNetV3-compatible image,
    attaches the pretrained MobileNetV3 feature extractor, then adds a small
    open/closed classifier head.
    """
    # IMAGE_SIZE is stored as (width, height), but Keras input shape expects
    # (height, width, channels).
    width, height = IMAGE_SIZE
    # Keep the exact same input shape as the old CNN:
    # one grayscale eye crop, 32 pixels high, 64 pixels wide, 1 channel.
    inputs = keras.Input(shape=(height, width, 1), name="eye_crop_grayscale")

    # Spatial augmentation happens inside the model during training only.
    # During prediction/live webcam use, Keras automatically disables these
    # random layers, so the same saved model is safe for inference.
    x = layers.RandomFlip("horizontal", name="random_flip")(inputs)
    # Small rotations simulate head/camera angle changes.
    x = layers.RandomRotation(0.04, fill_mode="nearest", name="random_rotation")(x)
    # Small zoom changes simulate slightly different crop sizes from dlib.
    x = layers.RandomZoom(
        height_factor=(-0.10, 0.10),
        width_factor=(-0.10, 0.10),
        fill_mode="nearest",
        name="random_zoom",
    )(x)

    # MobileNetV3 expects a larger image than 64x32, so resize inside the model.
    # This keeps realtime_perclos_demo_eyes.py unchanged.
    x = layers.Resizing(MOBILENET_INPUT_SIZE[0], MOBILENET_INPUT_SIZE[1], name="resize_for_mobilenet")(x)
    # MobileNetV3 expects RGB image input. Our crop is grayscale, so copy the
    # same channel three times instead of changing the detector pipeline.
    x = layers.Concatenate(axis=-1, name="gray_to_rgb")([x, x, x])

    # MobileNetV3 with include_preprocessing=True expects 0-255 image values.
    # Our data loader produces 0-1, so scale it back before entering MobileNet.
    x = layers.Rescaling(255.0, name="scale_to_255")(x)

    # Load MobileNetV3Small without its original ImageNet classification layer.
    # include_top=False removes the 1000-class ImageNet head.
    # pooling="avg" converts the final feature map into one feature vector.
    base_model = keras.applications.MobileNetV3Small(
        input_shape=(MOBILENET_INPUT_SIZE[0], MOBILENET_INPUT_SIZE[1], 3),
        include_top=False,
        include_preprocessing=True,
        weights=weights,
        pooling="avg",
    )
    # Freeze MobileNetV3 at first. The first training stage learns only the new
    # open/closed head, which is faster and less likely to overfit.
    base_model.trainable = False

    # Run the resized RGB crop through MobileNetV3 to get learned image features.
    x = base_model(x, training=False)
    # Dropout randomly removes some features during training to reduce overfitting.
    x = layers.Dropout(0.30, name="dropout")(x)
    # Final classifier head: two output probabilities, one for open and one for closed.
    outputs = layers.Dense(len(CLASSES), activation="softmax", name="open_closed_output")(x)

    # This full model includes preprocessing + MobileNetV3 + classifier head.
    # Saving this model makes it directly usable by realtime_perclos_demo_eyes.py.
    model = keras.Model(inputs=inputs, outputs=outputs, name="eye_state_mobilenetv3")
    # Compile tells Keras how to train:
    # Adam updates weights, crossentropy measures class error, accuracy is printed.
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base_model


def fine_tune_model(
    model: keras.Model,
    base_model: keras.Model,
    train_dataset: tf.data.Dataset,
    x_test: np.ndarray,
    y_test: np.ndarray,
    epochs: int,
    fine_tune_layers: int,
    class_weights: dict[int, float] | None,
) -> None:
    """Fine-tune the end of MobileNetV3 after the classifier head has learned.

    This is the second training stage. It lets the final MobileNet layers adapt
    to eye crops instead of staying purely ImageNet/general-image features.
    """
    # If the user sets --fine-tune-epochs 0, skip this second stage.
    if epochs <= 0:
        return

    # Allow MobileNetV3 layers to become trainable.
    base_model.trainable = True
    # Freeze most of MobileNetV3 and train only the last fine_tune_layers layers.
    # This keeps training stable with our smaller eye dataset.
    for layer in base_model.layers[:-fine_tune_layers]:
        layer.trainable = False
    for layer in base_model.layers:
        # BatchNorm layers can destabilize small fine-tuning datasets, so keep
        # their running statistics frozen.
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    # Use a very small learning rate for fine-tuning so pretrained visual
    # features are adjusted gently instead of overwritten.
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.00005),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        train_dataset,
        validation_data=(x_test, y_test),
        epochs=epochs,
        class_weight=class_weights,
    )


def parse_args() -> argparse.Namespace:
    """Define training options for MobileNetV3 transfer learning."""
    parser = argparse.ArgumentParser(description="Train MobileNetV3 transfer-learning eye classifier.")
    # First training stage: MobileNetV3 frozen, only the new classifier head learns.
    parser.add_argument("--epochs", type=int, default=12, help="Frozen-base training epochs.")
    # Second training stage: unfreeze the last MobileNetV3 layers and adapt them.
    parser.add_argument("--fine-tune-epochs", type=int, default=4, help="Extra epochs after unfreezing final layers.")
    # Controls how much of MobileNetV3 is allowed to change during fine-tuning.
    parser.add_argument("--fine-tune-layers", type=int, default=25, help="Number of final MobileNet layers to unfreeze.")
    # Number of images trained at once.
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size.")
    # "imagenet" means use pretrained visual features. "none" means train from scratch.
    parser.add_argument("--weights", choices=["imagenet", "none"], default="imagenet", help="Use ImageNet transfer weights or train MobileNet from scratch.")
    # Optional class balancing if open/closed image counts are uneven.
    parser.add_argument("--use-class-weights", action="store_true", help="Give smaller classes more training weight.")
    # Output model path. The realtime demo uses this file by default.
    parser.add_argument("--model-output", type=Path, default=TRANSFER_MODEL_PATH, help="Where to save the trained model.")
    return parser.parse_args()


def main() -> None:
    """Train, evaluate, and save the MobileNetV3 eye-state model."""
    # Read command-line training options.
    args = parse_args()
    # Load all images from data/raw/open and data/raw/closed.
    x, y = load_dataset()

    # Make sure both open and closed folders actually contain images.
    unique_classes = set(y.tolist())
    missing_classes = [label for index, label in enumerate(CLASSES) if index not in unique_classes]
    if missing_classes:
        raise RuntimeError(f"Missing training images for class folder(s): {', '.join(missing_classes)}")

    # Split into train/test sets. The test set is held out so we can estimate
    # accuracy on images not used for weight updates.
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # Build the augmented TensorFlow training pipeline.
    train_dataset = make_training_dataset(x_train, y_train, args.batch_size)
    # Optionally calculate class weights if open and closed counts are unbalanced.
    class_weights = compute_class_weights(y_train) if args.use_class_weights else None
    if class_weights:
        print("Class weights:", {CLASSES[index]: round(weight, 3) for index, weight in class_weights.items()})

    # Build the actual MobileNetV3 transfer-learning model.
    model, base_model = build_transfer_model(None if args.weights == "none" else args.weights)
    # Print the model layers so we can confirm MobileNetV3 is inside the model.
    model.summary()

    # Stop early if validation accuracy stops improving.
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=5,
            restore_best_weights=True,
        )
    ]

    # First training stage: only the new classifier head learns while
    # MobileNetV3 stays frozen.
    model.fit(
        train_dataset,
        validation_data=(x_test, y_test),
        epochs=args.epochs,
        callbacks=callbacks,
        class_weight=class_weights,
    )

    # Second training stage: unfreeze the last MobileNetV3 layers and fine-tune.
    fine_tune_model(
        model,
        base_model,
        train_dataset,
        x_test,
        y_test,
        args.fine_tune_epochs,
        args.fine_tune_layers,
        class_weights,
    )

    # Final evaluation on held-out test images.
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.4f}")

    # Confusion matrix and classification report show open-vs-closed mistakes.
    predictions = np.argmax(model.predict(x_test), axis=1)
    print(confusion_matrix(y_test, predictions))
    print(classification_report(y_test, predictions, target_names=CLASSES))

    # Save the model that realtime_perclos_demo_eyes.py will load.
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save(args.model_output)
    print(f"Saved model to {args.model_output}")


if __name__ == "__main__":
    main()
