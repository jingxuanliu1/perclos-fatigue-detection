from __future__ import annotations

"""Train the CNN eye-state classifier.

This module is the training stage of the project. It reads labeled eye crops
from data/raw/open and data/raw/closed, trains a CNN, evaluates it, and saves a
.keras model file. The saved model is later loaded by realtime_perclos_demo_eyes.py
to classify left and right eye crops in driver videos.

Project interaction:
data/raw/open + data/raw/closed -> this file -> models/*.keras -> video demo.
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


# PROJECT_ROOT points to the research/ folder.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Training images are stored as data/raw/open and data/raw/closed.
DATA_ROOT = PROJECT_ROOT / "data" / "raw"

# Trained .keras model files are saved into models/.
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "eye_state_cnn.keras"
AUGMENTED_MODEL_PATH = MODEL_DIR / "eye_state_cnn_strict_open.keras"


def build_model() -> keras.Model:
    """Build the CNN that classifies one cropped eye image as open or closed."""
    # IMAGE_SIZE is stored as (width, height), but Keras input uses (height, width, channels).
    width, height = IMAGE_SIZE
    model = keras.Sequential(
        [
            # One input image is a grayscale eye crop: 32 high, 64 wide, 1 channel.
            keras.Input(shape=(height, width, 1)),
            # These augmentation layers make the CNN less sensitive to small
            # camera changes, mirrored eyes, and slight head movement.
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.04, fill_mode="nearest"),
            layers.RandomZoom(
                height_factor=(-0.10, 0.10),
                width_factor=(-0.10, 0.10),
                fill_mode="nearest",
            ),
            # First convolution layer learns simple features such as edges and eyelid lines.
            layers.Conv2D(24, 3, activation="relu", padding="same"),
            # Pooling reduces image size and keeps the strongest learned features.
            layers.MaxPooling2D(),
            # Deeper    layers learn more complex open/closed eye patterns.
            layers.Conv2D(48, 3, activation="relu", padding="same"),
            layers.MaxPooling2D(),
            layers.Conv2D(96, 3, activation="relu", padding="same"),
            layers.MaxPooling2D(),
            # Flatten turns the image feature maps into a single vector.
            layers.Flatten(),
            # Dense layer combines the learned visual features into a decision.
            layers.Dense(96, activation="relu"),
            # Dropout reduces overfitting by randomly disabling neurons during training.
            layers.Dropout(0.30),
            # Final layer outputs one probability for each class: open and closed.
            layers.Dense(len(CLASSES), activation="softmax"),
        ]
    )
    model.compile(
        # Adam is a common optimizer that adjusts the CNN weights during training.
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        # Sparse categorical crossentropy is used because labels are integers: 0=open, 1=closed.
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model

# this is importance it fix the case the eye int eh darkness env the machine can not tell since eye are so small
def augment_image(image: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    """Make one training image slightly different each time the CNN sees it."""
    # Brightness/contrast/noise/blur are important because the driver videos
    # include dark frames, camera compression, and blurry eye crops.
    image = tf.image.random_brightness(image, max_delta=0.18)
    image = tf.image.random_contrast(image, lower=0.70, upper=1.35)

    # Add small random noise to simulate camera noise and compression artifacts.
    noise = tf.random.normal(shape=tf.shape(image), mean=0.0, stddev=0.035)
    image = image + noise

    # Randomly blur some images so the model is less fragile on blurry video frames.
    should_blur = tf.random.uniform(()) < 0.25
    blurred = tf.nn.avg_pool2d(
        tf.expand_dims(image, axis=0),
        ksize=3,
        strides=1,
        padding="SAME",
    )[0]
    image = tf.cond(should_blur, lambda: blurred, lambda: image)

    # Keep all pixel values inside the valid normalized image range.
    image = tf.clip_by_value(image, 0.0, 1.0)
    return image, label


def make_training_dataset(x_train: np.ndarray, y_train: np.ndarray, batch_size: int) -> tf.data.Dataset:
    """Create a fast TensorFlow training pipeline with augmentation enabled."""
    # Pair each image with its label.
    dataset = tf.data.Dataset.from_tensor_slices((x_train, y_train))
    # Shuffle prevents the model from seeing all open images then all closed images in order.
    # addtional the shuffle is improtant if the machine see a long sqeunce of yes, it may lean to open
    dataset = dataset.shuffle(buffer_size=len(x_train), reshuffle_each_iteration=True)
    # Apply augmentation to every training image.
    # dataset.map just mean it applied to all the function in the map
    dataset = dataset.map(augment_image, num_parallel_calls=tf.data.AUTOTUNE)
    # Train in mini-batches instead of one image at a time.
    dataset = dataset.batch(batch_size)
    # Prefetch prepares the next batch while the current batch is training.
    return dataset.prefetch(tf.data.AUTOTUNE)

# you need this balance weight so if one category have more picture it does not weight more 
# the reason we need this so if open  nor close can be over weight
# so the fewer weight class will get more weight so the machine is not bias
def compute_class_weights(y_train: np.ndarray) -> dict[int, float]:
    """Optional balancing when one class has fewer training images."""
    # Count how many examples exist for each class.
    counts = np.bincount(y_train, minlength=len(CLASSES))
    total = int(np.sum(counts))
    # create a empty directory
    weights: dict[int, float] = {}
    for class_index, count in enumerate(counts):
        if count > 0:
            # Smaller classes receive larger weights so the model pays attention to them.
            weights[class_index] = total / (len(CLASSES) * int(count))
    return weights

#load dataset - load your open/closed eye images into arrays
def load_dataset() -> tuple[np.ndarray, np.ndarray]:
    """Load all labeled eye images from data/raw/open and data/raw/closed."""
    # iter_labeled_images comes from perclos_utils.py.
    # iter_labeled_image(data_root): taht function [rpbably goes into
    #
    samples = list(iter_labeled_images(DATA_ROOT))
    if not samples:
        raise RuntimeError("No dataset found. Put eye images into data/raw/open and data/raw/closed.")
    # x contains image arrays, y contains numeric labels.
    x, y = zip(*samples)
    return np.stack(x), np.array(y, dtype="int64")

# reads training setting from the command line 
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the open/closed eye CNN with data augmentation.")
    parser.add_argument("--epochs", type=int, default=60, help="Maximum number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size.")
    parser.add_argument("--use-class-weights", action="store_true", help="Give small classes more weight during training.")
    parser.add_argument(
        "--model-output",
        type=Path,
        default=AUGMENTED_MODEL_PATH,
        help="Where to save the trained model.",
    )
    return parser.parse_args()


def main() -> None:
    # Read command-line options such as --epochs and --model-output.
    args = parse_args()
    # Load all images and labels from data/raw.
    x, y = load_dataset()
    # Check that both classes are present before training.
    unique_classes = set(y.tolist())
    missing_classes = [label for index, label in enumerate(CLASSES) if index not in unique_classes]
    if missing_classes:
        raise RuntimeError(f"Missing training images for class folder(s): {', '.join(missing_classes)}")

    # Stratify keeps the open/closed ratio similar in train and test splits.
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    train_dataset = make_training_dataset(x_train, y_train, args.batch_size)
    # Class weights are optional; by default this project trains without them.
    class_weights = compute_class_weights(y_train) if args.use_class_weights else None
    if class_weights:
        print("Class weights:", {CLASSES[index]: round(weight, 3) for index, weight in class_weights.items()})

    # Create the CNN architecture defined above.
    model = build_model()
    model.summary()

    # Early stopping avoids over-training if validation accuracy stops improving.
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=8,
            restore_best_weights=True,
        )
    ]

    # Train the model and validate it against the held-out test split.
    model.fit(
        train_dataset,
        validation_data=(x_test, y_test),
        epochs=args.epochs,
        callbacks=callbacks,
        class_weight=class_weights,
    )

    # Evaluate the final model on test data not used for gradient updates.
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.4f}")

    # Print detailed classification quality so we can see open vs closed mistakes.
    predictions = np.argmax(model.predict(x_test), axis=1)
    print(confusion_matrix(y_test, predictions))
    print(classification_report(y_test, predictions, target_names=CLASSES))

    # Save the trained model so the video demo can load it later.
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save(args.model_output)
    print(f"Saved model to {args.model_output}")


if __name__ == "__main__":
    main()
