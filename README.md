# Spot-ify — Vision-Based Smart Parking Lot Occupancy & Space Vacancy Detection

## Overview

Spot-ify finds parking spaces in an image with a custom PyTorch locator, then classifies every detected space as **vacant** or **occupied** with a second custom CNN. Both networks are written from scratch — no pretrained weights, no YOLO, no external inference API.

You can either let the locator find the spaces, or supply the exact parking-space polygons yourself.

## Quick start (Windows)

```bat
setup.bat
run.bat
```

`setup.bat` creates `.venv`, installs dependencies, creates the project folders, runs the tests, and offers to download the official PKLot archive (4.6 GB) plus the CUDA 12.8 PyTorch wheels when an NVIDIA GPU is present.

`run.bat` streams the date-diverse subset from the archive if the raw data is missing, preprocesses the crops, trains whichever model is missing, evaluates the classifier, then serves the app at `http://127.0.0.1:8501` (it moves to the next free port up to 8510).

This workspace already contains the archive, the preprocessed crops, both trained models and the evaluation artifacts, so `run.bat` skips straight to evaluation and the UI.

## What the app does

1. You upload an image (or pick one from `unused/manual_test_images/`).
2. Choose **Find spaces automatically** or **Use region polygons**.
   - Automatic mode runs the full-frame locator, which predicts a centre heatmap plus four corner offsets per space. A confidence slider (0.35–0.60) controls how many proposals survive. Adaptive multi-orientation detection (TTA) adds quarter-turn passes when the upright pass finds suspiciously few spaces, which recovers rotated or very large photos.
   - Polygon mode takes a JSON file (a template is downloadable in the UI) or pasted coordinates and skips the locator entirely.
3. Each resulting region is rectified to 64×64 and classified by the occupancy CNN.
4. The UI shows the annotated image, total spaces, occupied, vacant and occupancy percentage.

## Project layout

```text
application/          Streamlit UI, occupancy inference, TTA detection wrapper
  app.py
  parking_detection.py   crop rectification, inference, drawing, summaries
  space_detection.py     model loading and detect_parking_spaces (incl. TTA)
  regions_template.json  example polygon JSON offered in the UI
preprocessing/
  extract_pklot_subset.py  streams selected JPEG/XML pairs out of PKLot.tar.gz
  extract_spaces.py        XML contours -> rectified 64x64 crops + manifest.csv
  perspective.py           four-point homography helper for full-lot views
training/
  model.py                 the 64x64 occupancy CNN
  train.py                 classifier training + date-group split
  evaluate.py              held-out crop evaluation
  space_detector.py        the locator network, targets, loss, decoding, NMS, TTA fusion
  train_space_detector.py  locator training (the shipped model)
  train_space_detector_upgraded.py   rotation-robust locator experiment
  evaluate_space_detector.py         polygon benchmark CLI (single model or --compare)
dataset/raw/          PKLot.tar.gz plus the extracted PKLot/PKLot tree
dataset/processed/    manifest.csv, vacant/, occupied/
models/               trained checkpoints (see "Models")
results/              metrics, plots, splits, benchmark, demo files
unused/manual_test_images/   your own images for manual UI testing
tests/                pytest suite (24 tests)
config.py             paths and constants
main.py               preprocess / train / evaluate / app wrapper
```

## Dataset

Spot-ify uses the free **PKLot** dataset:

- Original project: https://web.inf.ufpr.br/vri/databases/parking-lot-database/
- Archive (about 4.6 GB): https://www.inf.ufpr.br/vri/databases/PKLot.tar.gz
- Kaggle mirror: https://www.kaggle.com/datasets/ammarnassanalhajali/pklot-dataset

Use the official archive: the Kaggle mirror is a Roboflow conversion and does not carry the original PKLot XML contours this pipeline reads. The expected location is `dataset/raw/PKLot.tar.gz`; the archive is kept packed and only the selected JPEG/XML pairs are streamed out.

This workspace holds **537 original JPEG/XML pairs from 12 capture dates** across PUCPR and UFPR04/UFPR05, in sunny, cloudy and rainy conditions. Preprocessing them yields **4,840 valid 64×64 crops** (3,924 vacant / 916 occupied). Invalid XML, missing images, corrupt files and malformed polygons are skipped safely.

Rebuild a subset of the same shape (all 12 capture dates, up to 45 frames each):

```bat
python preprocessing\extract_pklot_subset.py --archive dataset\raw\PKLot.tar.gz --output dataset\raw --limit 537 --per-group 45 --max-groups 12
```

Reproduce the crops from whatever raw frames are present (no limit processes all of them):

```bat
python preprocessing\extract_spaces.py --raw dataset\raw --output dataset\processed
```

`unused/manual_test_images/` is never read by preprocessing, training or evaluation; it exists only for the UI's manual-image mode.

## Models

| File | What it is | Input |
|---|---|---|
| `models/parking_cnn.pth` | Occupancy classifier (shipped) | 64×64 RGB crop |
| `models/space_detector.pth` | Pixel locator (shipped) | 512×288 frame |
| `models/space_detector_candidate.pth` | Rotation-robust locator experiment (not shipped) | 512×512 frame |
| `models/baseline_backup/` | Previous classifier/locator checkpoints and metrics | — |

The app loads `models/parking_cnn.pth` and `models/space_detector.pth`. Both are fully convolutional / fixed-crop CNNs, run on CUDA when available and fall back to CPU.

## Train

```bat
python training\train.py --epochs 12 --batch-size 32
python training\train_space_detector.py --epochs 30 --batch-size 4
```

The classifier trains on rectified crops; the locator trains on the PKLot polygons directly (centre heatmap + corner offsets, no pretrained backbone). Both select their train/validation/test partitions from whole capture dates, so no photo from a test date is ever trained on, and both fall back to CPU when CUDA is absent.

The optional rotation-robust experiment takes about 50 minutes on an RTX 4060:

```bat
python training\train_space_detector_upgraded.py --epochs 80
```

It writes only `models/space_detector_candidate.pth` (plus metrics, history and loss plot in `results/`), so the shipped locator is never touched. It trains on square letterboxed frames with quarter-turn, flip, zoom, small-rotation, stretch and colour augmentation, and selects the best epoch by the mean of upright and 90°-rotated validation F1.

## Evaluate

```bat
python training\evaluate.py
python training\evaluate_space_detector.py --model models\space_detector.pth
python training\evaluate_space_detector.py --compare models\baseline_backup\space_detector.pth models\space_detector_candidate.pth
python -m pytest -q
```

`evaluate.py` scores only the held-out crops recorded in `results/test_samples.json` — it refuses to fall back to training data. The locator benchmark reports polygon precision/recall/F1 at IoU 0.5 for upright, upright+TTA, rotated-90 and rotated-90+TTA views and writes `results/space_detector_benchmark.json`.

## Verified results in this workspace

Environment: Python 3.12.8, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128, OpenCV 4.10.0, Streamlit 1.67.0, NVIDIA GeForce RTX 4060 Laptop GPU.

### Occupancy classifier

12 epochs, batch 32, seed 42, date-grouped split. Best validation accuracy 0.9913.

| Partition | Crops | Vacant | Occupied | Capture dates |
|---|---:|---:|---:|---:|
| Train | 3,256 | 2,550 | 706 | 8 |
| Validation | 572 | 422 | 150 | 2 |
| Test | 1,012 | 952 | 60 | 2 |

Held-out test results (`results/evaluation_metrics.json`, confusion matrix and per-crop predictions in `results/`):

| Metric | Result |
|---|---:|
| Accuracy | 99.41% |
| Occupied precision | 98.21% |
| Occupied recall | 91.67% |
| Occupied F1 | 94.83% |

The test partition is strongly vacant-dominated (60 occupied crops), so occupied recall is the number to watch here rather than the headline accuracy.

### Space locator (shipped model)

Trained on 59 frames, validated on 23 and tested on 18 frames from held-out capture dates, 30 epochs:

| Metric | Result |
|---|---:|
| Precision (IoU 0.5) | 91.93% |
| Recall (IoU 0.5) | 85.24% |
| F1 (IoU 0.5) | 88.46% |

A separate benchmark on 100 held-out frames, including the adaptive TTA path the app actually uses:

| View | F1 | Proposals / frame |
|---|---:|---:|
| Upright | 0.829 | 55.4 |
| Rotated 90° | 0.0003 | 0.6 |
| Rotated 90° + TTA | 0.311 | 33.7 |

Both benchmark tables (shipped and candidate) come from `results/space_detector_benchmark.json`, produced with the locator's date split (`PUCPR/Cloudy/2012-09-12` and `UFPR04/Cloudy/2012-12-22` held out). `results/split_summary.json` has since been regenerated for the classifier, so rerunning the benchmark today selects different dates and will not reproduce these exact numbers.

### Rotation-robust candidate (not shipped)

Same 100 held-out frames, 80 epochs on 337 frames:

| View | F1 | Proposals / frame |
|---|---:|---:|
| Upright | 0.809 | 61.3 |
| Rotated 90° | 0.773 | 72.3 |
| Rotated 90° + TTA | 0.773 | 72.3 |

The candidate removes the shipped model's complete failure on quarter-turned input (0.000 → 0.773) at the cost of about two F1 points upright. It was kept as a candidate because the shipped model still wins the primary upright case and the one-click demo. To promote it:

```bat
copy models\space_detector_candidate.pth models\space_detector.pth
```

then restart the app. Remember its frame size is 512×512; the app reads that from the checkpoint.

### Demo frame

`results/heldout_demo_image.jpg` is a 99-space frame from PUCPR Cloudy 2012-09-12 (a held-out date for the shipped locator, a training date for the current classifier split). Automatic detection proposes 99 spaces; the classifier labels 24 occupied and 75 vacant, against 27 occupied in the XML. Annotated output: `results/heldout_demo_auto_prediction.jpg`.

Plots, metrics, splits, benchmarks and per-crop predictions are in `results/`.

## Run the app

```bat
run.bat
```

or

```bat
streamlit run application\app.py
python main.py app
```

For a one-click demo, upload `results/heldout_demo_image.jpg` and leave **Find spaces automatically** selected. For your own images from other cameras or angles, **Use region polygons** with `unused/manual_test_images/` is the reliable path.

## Known limitations

- **Automatic localization is PKLot-specific.** It was trained on 537 overhead frames from 12 capture dates of two Brazilian lots. Photos with perspective, different bay markings, oblique drone shots, low resolution or heavy occlusion will produce misplaced or missing outlines. A confidence threshold cannot close that domain gap.
- **Occupancy is only as good as the outline.** The classifier is 99.4% accurate on rectified PKLot crops; if an automatic outline is anchored on the wrong corners, the crop is wrong and the label is wrong even though the classifier behaved as designed.
- **Rotation.** The shipped locator detects essentially nothing on a quarter-turned lot (F1 0.000); the app's TTA recovers 0.311. The candidate reaches 0.773 but is not shipped.
- **The non-PKLot photo benchmark has never been run** — `unused/online_photos/` does not exist, so there are no measured results for internet photos beyond the qualitative warnings above.
- **Splits move between runs.** `training/train.py` searches for the most balanced date-group split for the current manifest, so the exact dates per partition can change when the dataset changes. The numbers above describe the models currently in `models/`.
- **Dataset scale.** Metrics come from a 537-frame subset of PKLot, not the full corpus; do not compare them with published full-dataset results.
- The 4.6 GB archive stays in `dataset/raw/PKLot.tar.gz`; `setup.bat` can resume a partial download.
- Video/streaming input is not implemented; the image pipeline is complete.

## Troubleshooting

- **"Model status: Missing"** — run `run.bat` (it trains anything missing) or `python training\train.py`.
- **"No parking spaces were found"** — the image is too far from PKLot's overhead style, or the confidence slider is too high. Switch to **Use region polygons**.
- **Outlines do not match the bays** — expected on non-PKLot images; supply polygons instead of trusting automatic detection.
- **`dataset/processed/manifest.csv` looks inconsistent with your crops** — rerun `python preprocessing\extract_spaces.py` and then `python training\train.py`; the split and held-out list are regenerated together.
- **Port already in use** — `run.bat` tries 8501 through 8510 automatically.
- **CUDA install failed during setup** — the CPU PyTorch build stays installed and everything runs, just slower.

## Tests

```bat
python -m pytest -q
```

24 tests cover the CNN and its checkpoint round-trip, group-disjoint splitting, crop rectification, region/polygon parsing, the perspective helper, PKLot preprocessing robustness, the locator's output shapes, polygon targets and decoding, confidence thresholding, rotation mapping, duplicate-merging NMS and the detector loss.

## Citation

Almeida, P., Oliveira, L. S., Silva Jr, E., Britto Jr, A., Koerich, A. “PKLot – A robust dataset for parking lot classification.” *Expert Systems with Applications*, 42(11), 4937–4949, 2015.
