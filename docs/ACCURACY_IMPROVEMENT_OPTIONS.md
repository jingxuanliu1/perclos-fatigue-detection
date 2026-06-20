# Accuracy Improvement Options

The current default classifier is:

```text
models/eye_state_mobilenetv3.keras
```

Older CNN models are stored in:

```text
models/old/
```

## Option 1: MobileNetV3 Transfer Learning

Status: implemented.

This replaces the small CNN with a pretrained MobileNetV3 model that is fine-tuned
for open/closed eye crops.

Pros:
- Better general image features than a small CNN trained from scratch.
- Good speed for both recorded video and live webcam.
- Runs locally without sending images to an API.
- Current best default choice.

Cons:
- Still depends on good eye crops.
- Can still fail with extreme head angle, blur, glasses reflection, or unusual lighting.
- Needs real validation labels to prove true accuracy.

Best use:
- Best overall choice for both recorded videos and webcam.

## Option 2: Hard-Example / Active Learning Dataset

Status: recommended next.

Save the frames where the model is wrong or uncertain, label only those difficult
eye crops, then retrain MobileNetV3.

Pros:
- Directly improves the exact cases that currently fail.
- Does not require labeling every frame.
- Strongest path toward publishable accuracy numbers.
- Helps both video and webcam because the model learns real failure cases.

Cons:
- Requires some human review.
- Needs careful train/test separation so accuracy is measured honestly.
- Improvement is gradual, not instant.

Best use:
- Best next step after MobileNetV3.

## Option 3: Better Landmark/Eye Detection

Status: possible future upgrade.

Replace or compare dlib eye detection with MediaPipe Face Mesh or another modern
face landmark detector.

Pros:
- Can improve eye crop quality.
- May work better on live webcam and head movement.
- Can reduce invalid/not_detected frames.

Cons:
- Requires changing the crop pipeline.
- A better detector does not automatically fix classifier errors.
- Need side-by-side testing with current dlib output.

Best use:
- Best when the eye crop is wrong, missing, or unstable.

## Recommendation

For the current project, the best order is:

```text
1. Use MobileNetV3 as the default model.
2. Build a hard-example validation/training set from videos 9, 10, 11, 12 and webcam tests.
3. Retrain MobileNetV3 with those difficult examples.
4. Only then consider replacing dlib with MediaPipe if crop quality remains the main issue.
```

For recorded video:

```text
MobileNetV3 + hard-example retraining is the best next improvement.
```

For live webcam:

```text
MobileNetV3 + hard-example retraining + temporal smoothing is the best practical setup.
```
