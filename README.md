# Driver Drowsiness Detection from Video

A computer vision pipeline that detects driver drowsiness in real time. A CNN classifies eye state (`open` vs. `closed`) from cropped eye images, while MediaPipe Face Landmarker locates the eyes in each video frame. An alert is raised only when the eyes stay closed continuously for a configurable time window — reducing false alarms from normal blinking.

> Built as a course project for a Computer Vision class. This is an educational prototype, **not** a certified automotive safety system.

## How it works

1. **Face & eye localization** — MediaPipe Face Landmarker finds facial landmarks per frame and crops the eye regions.
2. **Eye-state classification** — A CNN trained on the [MRL Eye Dataset](https://mrl.cs.vsb.cz/eyedataset.html) predicts whether each eye is open or closed.
3. **Temporal alerting** — The system only triggers a drowsiness alert if the "closed" probability stays above a threshold for a sustained duration (default: probability > 0.65 for ≥ 1.5 seconds), filtering out ordinary blinks.

## Results

The CNN was trained for 10 epochs (best checkpoint at epoch 6) on a subject-based train/test split (no identity leakage between splits):

| Metric | Closed | Open | Overall |
|---|---|---|---|
| Precision | 0.994 | 0.863 | — |
| Recall | 0.975 | 0.966 | — |
| F1-score | 0.985 | 0.912 | — |
| Accuracy | — | — | **0.974** |

Recall on the `closed` class is prioritized, since missing a drowsy state is more dangerous than a false alert. Full metrics, confusion matrix, and misclassified samples are in `outputs/evaluation/`.

## Project structure

```text
driver_drowsiness_project/
├── prepare_mrl_dataset.py     # Builds a subject-based train/test split from the MRL Eye Dataset
├── train.py                   # Trains the eye-state CNN
├── evaluate.py                # Evaluates the trained model (metrics, confusion matrix, misclassified samples)
├── detect_drowsiness.py       # Runs live/recorded-video drowsiness detection with temporal alerting
├── download_face_landmarker.py# Downloads the MediaPipe Face Landmarker model
├── smoke_test.py              # Quick environment sanity check
├── src/                       # Model, dataset, eye-cropping, and inference utilities
├── models/                    # Trained checkpoints and training curves
└── outputs/                   # Evaluation results and processed video output
```

## Getting started

### 1. Install dependencies

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
python smoke_test.py
```

### 2. Download the face landmarker model

```bash
python download_face_landmarker.py
```

This creates `assets/face_landmarker.task`.

### 3. Get the dataset

Download the [MRL Eye Dataset](https://mrl.cs.vsb.cz/eyedataset.html) and extract it. Filenames follow the pattern `subject_image_gender_glasses_eye-state_reflections_lighting_sensor.png`, where `eye-state` is `0` (closed) or `1` (open).

### 4. Prepare the data

```bash
python prepare_mrl_dataset.py --raw-dir "data/raw/mrlEyes_2018_01" --out-dir "data/processed" --overwrite
```

The split is subject-based, so the same person never appears in both train and test sets. Add `--max-per-class-per-split 3000` for a quick trial run.

### 5. Train

```bash
python train.py --data-dir data/processed --epochs 15 --batch-size 128
```

Produces `models/best_eye_state_cnn.pth` plus training curves.

### 6. Evaluate

```bash
python evaluate.py --data-dir data/processed --checkpoint models/best_eye_state_cnn.pth
```

Writes `outputs/evaluation/metrics.json`, `confusion_matrix.png`, and `misclassified_samples.png`.

### 7. Run drowsiness detection

On a recorded video:

```bash
python detect_drowsiness.py --source "sample_video.mp4" --checkpoint models/best_eye_state_cnn.pth --output outputs/sample_processed.mp4
```

On a webcam (press `q` to quit):

```bash
python detect_drowsiness.py --source 0 --checkpoint models/best_eye_state_cnn.pth --output outputs/webcam_processed.mp4
```

Tune sensitivity with `--close-threshold` (default 0.65) and `--alert-after` (default 1.5 seconds) — raise either if you get too many false alerts.

> Note: training works fine on Google Colab, but the live webcam demo (which opens an OpenCV window) should be run locally.

## Possible extensions

- Yawning detection
- Comparing the custom CNN against MobileNetV3
- Robustness analysis under low light and with glasses
- A live timeline plot of drowsiness probability

## License

Educational project — no license specified. Contact the author before reuse.
