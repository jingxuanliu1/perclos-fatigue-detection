# Detailed Function Walkthrough

This project is not class-based right now. It is a function-based pipeline. That means each file is a module, and each module contains functions that pass data to the next step.

The full model flow is:

```text
training images
  -> train_eye_state_cnn.py
  -> saved CNN model
  -> realtime_perclos_demo_eyes.py
  -> dlib eye crops + CNN prediction + EAR rules
  -> frame open/closed/not_detected
  -> 30-second sliding PERCLOS
  -> output video + output CSV
```

## 1. `src/perclos_utils.py`

### Module Purpose

This file contains shared helper functions. Both the training code and the video demo use it. If you want to understand the basic data format, start here.

### Constants

```python
IMAGE_SIZE = (64, 32)
```

This means every eye image becomes 64 pixels wide and 32 pixels tall before it enters the CNN.

```python
CLASSES = ["open", "closed"]
```

This defines the two labels used by the CNN.

```python
SUPPORTED_IMAGE_TYPES = ["*.png", "*.jpg", "*.jpeg", "*.bmp", "*.webp"]
```

This lets the dataset loader accept several common image formats.

### `ensure_dataset_folders(root)`

General purpose:

```text
Make sure data/raw/open and data/raw/closed exist.
```

Important lines:

```python
for label in CLASSES:
```

Loops through `open` and `closed`.

```python
(root / label).mkdir(parents=True, exist_ok=True)
```

Creates the folder if it does not already exist.

### `load_image_for_model(image_path)`

General purpose:

```text
Load one labeled training image and convert it into the exact format the CNN expects.
```

Important lines:

```python
keras.utils.load_img(...)
```

Reads the image from disk.

```python
color_mode="grayscale"
```

Converts the image to one color channel because eye openness does not need RGB color.

```python
target_size=(IMAGE_SIZE[1], IMAGE_SIZE[0])
```

Keras expects `(height, width)`, so the code reverses `IMAGE_SIZE`.

```python
array.astype("float32") / 255.0
```

Normalizes pixels from `0-255` into `0-1`. CNNs train better with small normalized numbers.

### `prepare_frame_for_model(frame)`

General purpose:

```text
Convert one eye crop from a video frame into CNN input format.
```

How it connects:

```text
realtime_perclos_demo_eyes.py crops the eye
  -> prepare_frame_for_model()
  -> CNN prediction
```

Important lines:

```python
if frame.ndim == 2:
```

Checks whether the crop is grayscale already.

```python
np.expand_dims(frame, axis=-1)
```

Adds the channel dimension so the image shape becomes compatible with Keras.

```python
image.resize(IMAGE_SIZE)
```

Resizes every crop to `64 x 32`.

### `crop_region(...)` and `center_eye_region(...)`

These are older baseline helpers. They crop a fixed area from the video. The final system uses dlib landmark crops instead, but these are kept for earlier experiments.

### `iter_labeled_images(data_root)`

General purpose:

```text
Read all images from data/raw/open and data/raw/closed and attach numeric labels.
```

Important lines:

```python
for class_index, label in enumerate(CLASSES):
```

Creates:

```text
open -> 0
closed -> 1
```

```python
for image_path in sorted(folder.glob(image_type)):
```

Finds all supported image files in each label folder.

```python
yield load_image_for_model(image_path), class_index
```

Returns one training image and one label at a time.

### `perclos_from_states(states)`

General purpose:

```text
Calculate PERCLOS = closed samples / valid samples.
```

Important line:

```python
closed_count = sum(state == "closed" for state in states)
```

Counts how many samples are closed.

### `drowsiness_label(perclos)`

General purpose:

```text
Convert a PERCLOS number into a display label.
```

Current thresholds:

```text
>= 40% -> severe
>= 20% -> moderate
< 20%  -> minor
```

## 2. `src/train_eye_state_cnn.py`

### Module Purpose

This file trains the CNN model. It takes labeled eye images from:

```text
data/raw/open
data/raw/closed
```

and saves a model into:

```text
models/eye_state_cnn_mrl_plus_custom.keras
```

### Constants

```python
PROJECT_ROOT = Path(__file__).resolve().parents[1]
```

Finds the `research` folder.

```python
DATA_ROOT = PROJECT_ROOT / "data" / "raw"
```

Points to the training dataset.

```python
MODEL_DIR = PROJECT_ROOT / "models"
```

Points to the folder where trained models are saved.

### `build_model()`

General purpose:

```text
Define the CNN architecture.
```

Input:

```text
one grayscale eye crop, shape 32 x 64 x 1
```

Output:

```text
probability of open
probability of closed
```

Important blocks:

```python
keras.Input(shape=(height, width, 1))
```

Tells Keras the input image size.

```python
layers.RandomFlip("horizontal")
layers.RandomRotation(...)
layers.RandomZoom(...)
```

Data augmentation inside the model. This helps the CNN handle small changes in eye direction, crop position, and left/right mirroring.

```python
layers.Conv2D(...)
layers.MaxPooling2D()
```

The convolution layers learn visual features such as eyelid lines, dark pupil area, and eye shape.

```python
layers.Flatten()
layers.Dense(...)
```

Converts learned visual features into a final classification.

```python
layers.Dense(len(CLASSES), activation="softmax")
```

Produces two probabilities: `open` and `closed`.

### `augment_image(image, label)`

General purpose:

```text
Artificially change training images so the model is less fragile.
```

Important lines:

```python
tf.image.random_brightness(...)
tf.image.random_contrast(...)
```

Simulates different lighting.

```python
tf.random.normal(...)
```

Adds camera-like noise.

```python
tf.nn.avg_pool2d(...)
```

Creates a blurred version of the image.

```python
tf.cond(should_blur, ...)
```

Randomly chooses whether to blur this training image.

### `make_training_dataset(...)`

General purpose:

```text
Turn NumPy arrays into a fast TensorFlow training dataset.
```

Important lines:

```python
dataset.shuffle(...)
```

Randomizes training order.

```python
dataset.map(augment_image, ...)
```

Applies augmentation to each training image.

```python
dataset.batch(batch_size)
```

Groups images into batches.

### `compute_class_weights(y_train)`

General purpose:

```text
Optionally balance open/closed classes if one class has fewer images.
```

This is only used if you run training with:

```powershell
--use-class-weights
```

### `load_dataset()`

General purpose:

```text
Load all labeled images from data/raw.
```

Connection:

```text
perclos_utils.iter_labeled_images()
  -> load_dataset()
  -> train/test split
```

### `parse_args()`

General purpose:

```text
Read command-line options such as epochs, batch size, and model output path.
```

### `main()`

General purpose:

```text
Run the full training process.
```

Step-by-step:

```text
1. Read command-line arguments.
2. Load training images.
3. Check that both open and closed images exist.
4. Split data into training and testing sets.
5. Build training dataset with augmentation.
6. Build the CNN.
7. Train the CNN.
8. Evaluate test accuracy.
9. Print confusion matrix and classification report.
10. Save the model.
```

## 3. `src/analyze_video_perclos_dlib81.py`

### Module Purpose

This was an earlier analysis script, but the final demo still imports two important items from it:

```python
DEFAULT_PREDICTOR
crop_eye()
```

### `DEFAULT_PREDICTOR`

General purpose:

```text
Path to the dlib 81-point face landmark file.
```

The final demo uses this file to locate eye landmarks.

### `crop_eye(gray, eye_points, image_size=(64, 32))`

General purpose:

```text
Take six eye landmark points and crop a rectangular eye image.
```

Important lines:

```python
x1, y1 = np.amin(eye_points, axis=0)
x2, y2 = np.amax(eye_points, axis=0)
```

Finds the bounding box around the eye landmarks.

```python
cx, cy = ...
```

Finds the center of the eye.

```python
width = max((x2 - x1) * 1.8, 12)
height = ...
```

Makes the crop larger than the exact landmark box so eyelids and eye area are included.

```python
crop = gray[min_y:max_y, min_x:max_x]
```

Extracts the eye crop from the grayscale frame.

### Other functions in this file

`detect_eye_crops()`, `predict_eye_state()`, and `main()` are from an older CSV-only analysis version. The final visual demo is now in `realtime_perclos_demo_eyes.py`.

## 4. `src/realtime_perclos_demo_eyes.py`

### Module Purpose

This is the final video/PERCLOS demo. It creates:

```text
annotated video
CSV result file
real-time style PERCLOS graph
left/right eye crop display
```

### Important Data Flow

```text
video frame
  -> detect_named_eye_crops()
  -> predict_single_eye()
  -> decide_eye_state()
  -> apply_left_eye_consistency()
  -> apply_two_eye_strong_closed_rule()
  -> combine_eye_states()
  -> calculate_perclos()
  -> compose_frame()
  -> output MP4 + CSV
```

### `parse_args()`

General purpose:

```text
Read all command-line settings for the demo.
```

Important arguments:

```text
--video           input video
--model           trained CNN
--output-video    annotated result video
--output-csv      numeric PERCLOS result
--sample-rate     how many frames per second are analyzed
--window-sec      PERCLOS window size
--update-sec      how often PERCLOS updates
--decision-mode   cnn / ear / hybrid
```

### `eye_aspect_ratio(eye_points)`

General purpose:

```text
Calculate EAR, a geometry-based eye openness score.
```

Concept:

```text
EAR = vertical eye opening / horizontal eye width
```

Lower EAR usually means more closed. Higher EAR usually means more open.

### `detect_named_eye_crops(...)`

General purpose:

```text
Detect the face, find landmarks, crop left and right eyes, and calculate EAR.
```

Important blocks:

```python
if resize_scale != 1.0:
```

Shrinks the frame before detection to make dlib faster.

```python
gray = cv2.cvtColor(...)
```

Converts frame to grayscale for dlib and CNN preprocessing.

```python
faces = detector(gray, 0)
```

Finds faces.

```python
face = max(faces, key=...)
```

If multiple faces are found, use the largest face.

```python
points = face_utils.shape_to_np(shape)
```

Converts dlib landmarks into a NumPy array.

```python
left_points = points[36:42]
right_points = points[42:48]
```

Gets the six eye landmarks for each eye.

```python
crop_eye(gray, left_points)
crop_eye(gray, right_points)
```

Crops the left and right eye images.

### `model_classes(model)`

General purpose:

```text
Check whether the loaded CNN is the current 2-class model or an older 3-class model.
```

Current final model uses:

```text
open
closed
```

### `predict_single_eye(...)`

General purpose:

```text
Run the CNN on one eye crop.
```

Important lines:

```python
prepare_frame_for_model(crop)
```

Resizes and normalizes the crop.

```python
model.predict(...)
```

Gets CNN probabilities.

```python
closed_probability = ...
```

Extracts the probability for the `closed` class.

### `decide_eye_state(...)`

General purpose:

```text
Rule 1: combine CNN and EAR for one eye.
```

Why this exists:

```text
CNN alone sometimes mistakes narrow-open eyes as closed.
EAR alone sometimes mistakes closed eyes as open.
So this function uses both.
```

Important thresholds:

```text
clear_closed_ear
clear_open_ear
strong_closed_probability
conservative_closed_probability
```

### `apply_left_eye_consistency(...)`

General purpose:

```text
Rule 2: reduce false closed predictions on the right eye.
```

Logic:

```text
If left eye is open and right eye is closed,
change right eye to open unless the right eye has very strong closed evidence.
```

This fixes cases where the right-eye crop is narrow but still actually open.

### `apply_two_eye_strong_closed_rule(...)`

General purpose:

```text
Rules 3 and 4: recover true closed-eye frames that were mislabeled as open.
```

Rule 3:

```text
If both CNN probabilities are strongly closed and eyes are not wide open,
force both eyes to closed.
```

Rule 4:

```text
If both EAR values are narrow together,
force both eyes to closed.
```

This fixes dark-video examples where the face visibly has closed eyes but the model says open.

### `combine_eye_states(...)`

General purpose:

```text
Convert left-eye and right-eye states into one final frame state.
```

Logic:

```text
both eyes closed -> frame closed
one eye open -> frame open
no valid eye -> not_detected
```

### `calculate_perclos(...)`

General purpose:

```text
Calculate PERCLOS inside the current sliding window.
```

Formula:

```text
PERCLOS = closed_count / valid_count
```

Important:

```text
not_detected frames are not counted as open or closed.
```

### `window_is_ready(...)`

General purpose:

```text
Prevent PERCLOS from being trusted before enough seconds are available.
```

For a 30-second window, it waits until the window is about 30 seconds long.

### Drawing functions

These functions create the visualization:

```text
draw_text_block()
draw_graph()
render_eye_crop()
compose_frame()
```

They do not change the ML result. They only draw the video panel, labels, eye crops, and graph.

### `main()`

General purpose:

```text
Run the full demo from video input to video/CSV output.
```

Step-by-step:

```text
1. Read command-line arguments.
2. Check that video/model/dlib predictor exist.
3. Load CNN model.
4. Load dlib face detector and landmark predictor.
5. Open the video.
6. Prepare the output MP4 writer.
7. Loop through all frames.
8. On sampled frames, run dlib + CNN + rules.
9. Store predictions in a 30-second deque.
10. Update PERCLOS once per second.
11. Draw visualization frame.
12. Write output frame to MP4.
13. Save CSV rows at the end.
```

## 5. `src/import_mrl_eye_dataset.py`

### Module Purpose

Imports public MRL eye images into your training dataset.

Connection:

```text
MRL dataset
  -> data/raw/open and data/raw/closed
  -> train_eye_state_cnn.py
```

### `parse_args()`

Reads command-line options:

```text
where MRL dataset is
where output training folder is
maximum open images
maximum closed images
```

### `eye_state_from_name(image_path)`

Reads the MRL file name and decides whether the image is open or closed.

In the MRL dataset naming format:

```text
0 -> closed
1 -> open
```

### `main()`

Copies selected images into:

```text
data/raw/open
data/raw/closed
```

## 6. `src/export_labeled_eye_crops_from_video.py`

### Module Purpose

Use this when you know a time segment label manually.

Example:

```text
from 300s to 330s, eyes are closed
```

This script crops eyes from that segment and saves them into the correct training folder.

### `parse_segment(text)`

Reads a segment written like:

```text
start_sec:end_sec:label
```

Example:

```text
300:330:closed
```

### `parse_args()`

Reads command-line options:

```text
input video
dlib predictor
output dataset folder
segments
sample rate
resize scale
filename prefix
```

### `export_eye_crops(...)`

Main worker function.

Step-by-step:

```text
1. Open video.
2. Go to the start time of each labeled segment.
3. Sample frames at sample-rate FPS.
4. Detect face landmarks.
5. Crop left and right eyes.
6. Save crops into data/raw/open or data/raw/closed.
```

### `main()`

Parses arguments and calls `export_eye_crops()`.

## 7. `src/export_prediction_review_crops.py`

### Module Purpose

Find model predictions that need human review.

Example:

```text
Model says closed.
You review whether it is really closed or actually open.
```

This helps improve the dataset by collecting hard examples.

### `model_classes(model)`

Checks whether the model output has 2 classes or 3 classes.

### `predict_eye(model, classes, crop)`

Runs the CNN on one crop and returns:

```text
predicted label
closed probability
```

### `write_review_image(...)`

Creates one review image that combines:

```text
full video frame
eye crop
timestamp
prediction label
probability
```

This makes manual review easier.

### `main()`

Step-by-step:

```text
1. Load video and model.
2. Sample frames.
3. Detect eye crops.
4. Predict each eye.
5. Save predicted-closed examples.
6. Write a manifest CSV.
```

## 8. `src/create_review_contact_sheet.py`

### Module Purpose

Creates a single large contact sheet from many review preview images.

Connection:

```text
export_prediction_review_crops.py creates many preview images
  -> create_review_contact_sheet.py combines them
  -> easier manual review
```

### `parse_args()`

Reads:

```text
review folder
output filename
maximum number of preview images
```

### `main()`

Step-by-step:

```text
1. Find preview images.
2. Resize each image into a thumbnail.
3. Arrange thumbnails into a grid.
4. Save the contact sheet image.
```

## What You Should Read First

If your goal is to understand the final system, read in this order:

```text
1. perclos_utils.py
2. train_eye_state_cnn.py
3. analyze_video_perclos_dlib81.py, only crop_eye()
4. realtime_perclos_demo_eyes.py
```

If your goal is to understand dataset improvement, read:

```text
1. export_prediction_review_crops.py
2. create_review_contact_sheet.py
3. export_labeled_eye_crops_from_video.py
4. import_mrl_eye_dataset.py
```

