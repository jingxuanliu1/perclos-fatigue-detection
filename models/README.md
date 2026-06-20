# Model Files

This folder contains the current trained eye-state classifier:

```text
eye_state_mobilenetv3_oace.keras
```

The model predicts whether a cropped eye image is open or closed.

The live and video demo scripts use this model together with the dlib landmark predictor in `reference/`.

