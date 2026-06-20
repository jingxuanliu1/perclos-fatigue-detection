# Dataset Notes

The repository does not include raw image datasets or driving videos.

## Datasets Used

### OACE - Open and Close Eyes Dataset

Used as a large open/closed eye-image training set.

Local project source folder:

```text
data/external/oace_open_close_eyes/
```

### MRL Eye Dataset

Used for open/closed eye examples with variation such as glasses, reflection, and lighting.

Local project source folder:

```text
data/external/mrl_eye_dataset/
```

### Custom Video Eye Crops

Project-specific hard examples were exported from the test videos to review failure cases and improve future retraining.

## Expected Training Folder Format

After downloading/importing datasets, organize training images like this:

```text
data/raw/open/
data/raw/closed/
```

Then train with:

```powershell
python src\train_eye_state_transfer.py
```

## Why Raw Data Is Excluded

Raw datasets, videos, generated result videos, and packaged EXE files are large and should not be committed directly to GitHub.

Use GitHub Releases or cloud storage for large demo packages and videos.

