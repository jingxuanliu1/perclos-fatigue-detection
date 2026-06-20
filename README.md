# Real-Time PERCLOS Driver Fatigue Detection

This repository contains the machine-learning code for a real-time PERCLOS driver fatigue monitoring system.

The system detects face and eye regions from video or webcam frames, classifies left and right eyes as open or closed, applies hybrid decision rules, and calculates PERCLOS using a sliding time window.

## Main Features

- Recorded video analysis.
- Live webcam analysis.
- Dlib 81-point facial landmark eye cropping.
- MobileNetV3 transfer-learning eye-state classifier.
- Left-eye and right-eye predictions shown separately.
- Hybrid decision rules using CNN probability, eye aspect ratio, dark-center evidence, and left/right consistency.
- Real-time PERCLOS value and graph.
- Not-detected state when face or eyes cannot be reliably detected.

## Repository Structure

```text
.
  src/
    realtime_perclos_demo_eyes.py      Final video/webcam PERCLOS demo
    train_eye_state_transfer.py        MobileNetV3 transfer-learning training
    perclos_utils.py                   Shared PERCLOS/data/model helpers
    analyze_video_perclos_dlib81.py    Dlib landmark eye crop helper
    import_oace_dataset.py             OACE dataset import helper
    import_mrl_eye_dataset.py          MRL dataset import helper
    webcam_exe_launcher.py             Windows EXE launcher entry point
  models/
    eye_state_mobilenetv3_oace.keras   Current trained model
  reference/
    shape_predictor_81_face_landmarks.dat
  data/
    raw/
      open/
      closed/
  docs/
    Additional notes and code walkthrough documents
  requirements.txt
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Train the Model

Place open-eye and closed-eye images into:

```text
data/raw/open/
data/raw/closed/
```

Then run:

```powershell
python src\train_eye_state_transfer.py --output models\eye_state_mobilenetv3_oace.keras
```

## Run on a Recorded Video

```powershell
python src\realtime_perclos_demo_eyes.py --video "path\to\driver_video.mp4" --model models\eye_state_mobilenetv3_oace.keras --predictor reference\shape_predictor_81_face_landmarks.dat --sample-rate 5 --window-sec 30 --update-sec 1 --decision-mode hybrid
```

## Run on Webcam

```powershell
python src\realtime_perclos_demo_eyes.py --camera-index 0 --model models\eye_state_mobilenetv3_oace.keras --predictor reference\shape_predictor_81_face_landmarks.dat --sample-rate 3 --window-sec 30 --update-sec 1 --decision-mode hybrid --no-save-video
```

Camera index notes:

- `0` is usually the built-in webcam.
- `1` or `2` may be an external USB camera.

## PERCLOS Calculation

```text
PERCLOS = closed-eye valid frames / total valid detected-eye frames
```

The current demo uses a 30-second sliding window and updates the result every second.

Frames where face or eyes are not detected are counted as invalid instead of being forced into open or closed.

## Accuracy Note

The trained MobileNetV3 classifier reached about 98% accuracy on held-out cropped eye images. This is classifier-level accuracy only.

It is not the final reliability of the whole fatigue-detection system, because real video performance also depends on face detection, landmark quality, lighting, glasses reflection, motion blur, head pose, small-eye cases, and frame sampling rate.

## Dataset References

Raw datasets are not included in this repository. See `DATASETS.md`.

## Packaged Webcam Demo

The Windows webcam demo package is not stored in this Git repository because it is large.

If needed, upload `PERCLOS_Webcam_Demo_package.zip` as a GitHub Release asset instead of committing it to the repository.

