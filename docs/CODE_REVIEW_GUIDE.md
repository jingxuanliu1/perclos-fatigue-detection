# PERCLOS Code Review Guide

This guide is the recommended reading order for the final project code. Start with the files in the main path first. The other scripts are older experiments or helper tools.

## Main Folder Structure

```text
research/
  README.md
  requirements.txt
  CODE_REVIEW_GUIDE.md
  src/
    perclos_utils.py
    train_eye_state_cnn.py
    realtime_perclos_demo_eyes.py
    analyze_video_perclos_dlib81.py
    import_mrl_eye_dataset.py
    export_labeled_eye_crops_from_video.py
    export_prediction_review_crops.py
    create_review_contact_sheet.py
    older_experiment_scripts...
  data/
    raw/
      open/
      closed/
    external/
    review/
  models/
    eye_state_cnn_mrl_plus_custom.keras
    9_result_sensitive_full.mp4
    10_result_sensitive_full.mp4
    11_result_sensitive_full.mp4
    12_result_sensitive_full.mp4
    archived_old_videos_2026-05-25/
```

## Reading Order

### 1. `src/perclos_utils.py`

Start here because it defines the shared basics:

- image size used by the CNN
- class names: `open`, `closed`
- how images are loaded and resized
- how PERCLOS is calculated
- how PERCLOS is converted into `minor`, `moderate`, or `severe`

### 2. `src/train_eye_state_cnn.py`

Read this second. This file trains the CNN model using images in:

```text
data/raw/open
data/raw/closed
```

Important parts:

- `build_model()` defines the CNN architecture.
- `augment_image()` changes brightness, contrast, blur, and noise during training.
- `load_dataset()` loads the labeled eye images.
- `main()` trains, evaluates, prints the confusion matrix, and saves the model.

Current main model:

```text
models/eye_state_cnn_mrl_plus_custom.keras
```

### 3. `src/realtime_perclos_demo_eyes.py`

Read this third. This is the final demo pipeline.

It does:

- reads the input video
- detects face landmarks using dlib
- crops left and right eyes
- runs CNN classification on each eye
- calculates EAR from landmarks
- applies the final decision rules
- calculates PERCLOS with a 30-second sliding window
- writes the annotated MP4 and CSV

The four main decision rules are:

```text
1. CNN + EAR hybrid eye classification.
2. Left-eye consistency rule.
3. Strong two-eye closed rule.
4. Narrow-EAR closed rule.
```

### 4. `src/analyze_video_perclos_dlib81.py`

This file contains the original dlib 81-landmark crop logic. The final demo imports `crop_eye()` and `DEFAULT_PREDICTOR` from here.

### 5. Dataset Helper Scripts

Use these only when changing or expanding the dataset:

```text
src/import_mrl_eye_dataset.py
src/export_labeled_eye_crops_from_video.py
src/export_prediction_review_crops.py
src/create_review_contact_sheet.py
```

### 6. Older Experiment Scripts

These are kept for history but are not the main final pipeline:

```text
src/analyze_video_perclos.py
src/analyze_video_perclos_eye_detect.py
src/auto_label_manifest_with_cnn.py
src/auto_label_with_opencv.py
src/calculate_perclos_from_labels.py
src/extract_perclos_windows.py
src/extract_video_frames.py
src/label_perclos_frames.py
src/predict_eye_state.py
src/realtime_perclos_demo(draw).py
```

## How To Run The Final Demo

From PowerShell:

```powershell
cd C:\Research\2026-05-12\files-mentioned-by-the-user-persistent\research
.\.venv\Scripts\Activate.ps1
```

Example:

```powershell
python src\realtime_perclos_demo_eyes.py --video "C:\Research\2026-05-12\files-mentioned-by-the-user-persistent\12.mp4" --model "models\eye_state_cnn_mrl_plus_custom.keras" --output-video "models\12_result_review.mp4" --output-csv "models\12_result_review.csv" --sample-rate 5 --window-sec 30 --update-sec 1 --closed-threshold 0.60 --resize-scale 0.5 --decision-mode hybrid --ear-threshold 0.20
```

## Current Output Videos

Only the newest full result videos are left in the main `models` folder:

```text
9_result_sensitive_full.mp4
10_result_sensitive_full.mp4
11_result_sensitive_full.mp4
12_result_sensitive_full.mp4
```

Older generated MP4s were moved to:

```text
models/archived_old_videos_2026-05-25
```

