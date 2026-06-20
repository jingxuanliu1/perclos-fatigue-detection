# Live Webcam Usage

The final demo script now supports two input modes:

```text
1. Video file mode: read frames from an MP4 file.
2. Live camera mode: read frames directly from a webcam.
```

Both modes use the same pipeline:

```text
frame
  -> dlib face landmarks
  -> left/right eye crops
  -> MobileNetV3 open/closed prediction
  -> EAR eye-openness measurement
  -> correction rules
  -> 30-second sliding PERCLOS
  -> display panel + optional saved video/CSV
```

## Run Live Webcam

Open PowerShell:

```powershell
cd C:\Research\2026-05-12\files-mentioned-by-the-user-persistent\research
.\.venv\Scripts\Activate.ps1
```

Run the live camera:

```powershell
python src\realtime_perclos_demo_eyes.py --camera-index 0 --output-video "models\live_camera_result.mp4" --output-csv "models\live_camera_result.csv" --sample-rate 3 --window-sec 30 --update-sec 1 --closed-threshold 0.60 --resize-scale 0.5 --decision-mode hybrid --ear-threshold 0.20
```

Press `q` in the camera window to stop.

## Run Live Without Saving MP4

This is faster and avoids creating a huge video file:

```powershell
python src\realtime_perclos_demo_eyes.py --camera-index 0 --output-csv "models\live_camera_result.csv" --sample-rate 3 --window-sec 30 --update-sec 1 --closed-threshold 0.60 --resize-scale 0.5 --decision-mode hybrid --ear-threshold 0.20 --no-save-video
```

## What Changed In Code

The main script has a new camera option:

```text
--camera-index 0
```

When this value is `0` or higher, the code uses:

```python
cv2.VideoCapture(args.camera_index, cv2.CAP_DSHOW)
```

instead of:

```python
cv2.VideoCapture(str(video_path))
```

The rest of the ML pipeline stays the same.

The default model is now:

```text
models/eye_state_mobilenetv3.keras
```

Older CNN backup models are stored in:

```text
models/old/
```

You only need `--model` if you want to test one of those older backup models.

## Useful Settings

```text
--camera-index 0      default webcam
--camera-index 1      second webcam, if available
--sample-rate 3       analyze 3 frames per second, faster for live CPU use
--sample-rate 5       more detailed but slower
--resize-scale 0.5    resize frame before dlib detection for speed
--no-save-video       show live result but only save CSV
--max-sec 60          run live camera for 60 seconds, then stop automatically
--min-closed-samples 2  weak closed labels must repeat before PERCLOS counts them
--strong-closed-probability 0.90  strong closed labels still count immediately
--disable-temporal-smoothing  turn off smoothing and use raw frame decisions
```
