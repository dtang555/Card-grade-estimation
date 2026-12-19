# Card Grade Estimation

[![CI](https://github.com/dtang555/Card-grade-estimation/actions/workflows/ci.yml/badge.svg)](https://github.com/dtang555/Card-grade-estimation/actions/workflows/ci.yml)

<<<<<<< ours
**Live demo:** https://huggingface.co/spaces/dtang555/card-grade-estimator
=======
**Live demo:** LIVE_DEMO_URL
>>>>>>> theirs

Estimating the PSA grade (1-10) of a Pokemon trading card from photos of its front and back, using a PyTorch model trained on real graded cards, with a web app for testing your own cards.

*Not affiliated with or endorsed by PSA. Grades in the training data come from PSA-graded cards, but this model's output is only an estimate.*

## Overview

Given a front and back image of a card, the model predicts a single number: the expected PSA grade. Both views go through one shared ResNet18 backbone, and their features are combined by a small regression head. A React web app backed by a Flask inference API lets you upload your own photos and see a live prediction, with an automatic cropping step that isolates the card from slab casing and background clutter first. It ships as one Docker image, is tested and built in GitHub Actions, and deploys automatically to Azure Container Apps.

The project includes data cleaning, a reproducible split, honest baselines, GPU training, evaluation that doesn't hide behind class imbalance, and a deployable demo with real debugging along the way.

## Dataset

- **Source:** [`jyesr/pokemon-tcg-grading`](https://huggingface.co/datasets/jyesr/pokemon-tcg-grading) on Hugging Face.
- **Contents:** 25,861 cards with both a front and back scan and PSA metadata (grade, cert ID, card name, year, set).
- **Labels:** PSA grade strings (for example `GEM MT 10`) parsed to numbers. Not independently re-verified against PSA's cert lookup.
- **Cleaning:** rows without a grade, "Authentic" cards, and half grades (such as 8.5) are dropped. Only cards with both a front and back image are kept.
- **Split:** 80/10/10 train/val/test (20,688 / 2,586 / 2,587 cards), stratified by grade and split by card ID so both sides of a card are always in the same split.
- **Licensing:** the dataset page did not show a license when checked. The data is not redistributed in this repo; download it with the script below.

**Grade distribution (25,861 cards):** heavily skewed toward high grades.

| Grade | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Cards | 153 | 89 | 177 | 368 | 904 | 1,550 | 2,124 | 2,391 | 6,222 | 11,883 |

## Approach

1. **Preprocessing:** images are rotated to portrait, resized to 352x512, and cached to disk (`data/interim/images/`).
2. **Model:** ImageNet-pretrained ResNet18, shared between the front and back views. The two 512-dimensional feature vectors are concatenated and passed through a small MLP to one output.
3. **Training:** regression with Smooth L1 loss, AdamW (lr 3e-4, weight decay 1e-4), batch size 16, no data augmentation. The checkpoint with the best validation balanced MAE is kept.
4. **Class weighting:** because grades 9-10 make up 70% of cards, the loss for each sample is scaled by an inverse-sqrt-frequency weight per grade. This is the single change with the largest effect on the model (see Results).
5. **Metrics:**
   - **MAE:** mean absolute error between predicted and true grade.
   - **Balanced MAE:** the per-grade MAE values averaged with equal weight per grade, so common grades can't hide poor performance on rare ones.
   - **Exact / within-1:** rounded prediction equals (or is within 1 of) the true grade.

## Results

Baselines on the test set (2,587 cards):

| Baseline | MAE | Balanced MAE | Exact |
|---|---|---|---|
| Always predict 10 | 1.300 | 4.500 | 46.0% |
| Always predict 9 (median) | 1.219 | 3.700 | 24.0% |

Model results, same test set:

| Model | MAE | Balanced MAE | Exact | Within 1 |
|---|---|---|---|---|
| ResNet18, two views, unweighted | 0.938 | 1.440 | 26.5% | 88.1% |
| **ResNet18, two views, class-weighted** | **0.673** | **1.218** | **52.0%** | **89.6%** |

Class weighting was necessary, not just helpful: the unweighted model's best checkpoint by validation loss had actually collapsed, never once rounding a prediction to grade 10 even for cards that were true 10s. The weighted model doesn't have this failure mode.

A follow-up run with a lower learning rate (1.5e-4), 20 epochs, and light augmentation (small rotation, color jitter) scored about the same balanced MAE (1.208 vs 1.218) but worse on every other metric (MAE 0.782, exact 40.7%). Validation metrics were noisy epoch-to-epoch in both runs, so single-checkpoint selection can vary more than the two setups actually differ. This is an open problem, not a settled regression, see Roadmap.

Per-grade results for the class-weighted model (test split):

| True grade | Cards | MAE | Mean prediction | Exact | Within 1 |
|---|---|---|---|---|---|
| 1 | 15 | 1.06 | 2.06 | 73.3% | 73.3% |
| 2 | 9 | 2.55 | 4.55 | 11.1% | 22.2% |
| 3 | 17 | 1.91 | 4.86 | 23.5% | 52.9% |
| 4 | 37 | 1.62 | 5.32 | 27.0% | 56.8% |
| 5 | 91 | 1.29 | 5.68 | 25.3% | 69.2% |
| 6 | 155 | 0.97 | 6.20 | 32.3% | 79.4% |
| 7 | 213 | 0.95 | 7.07 | 33.8% | 78.9% |
| 8 | 239 | 0.79 | 8.26 | 40.2% | 85.8% |
| 9 | 622 | 0.51 | 9.00 | 59.2% | 95.5% |
| 10 | 1,189 | 0.53 | 9.47 | 59.8% | 94.4% |

![Confusion matrix](reports/figures/confusion_matrix_full_weighted.png)

## Web app

```
 Browser (React + Vite)                Flask API (gunicorn)                 PyTorch
 ─────────────────────                 ─────────────────────                ────────────────────
 upload front + back  ── POST ──▶  /api/predict                          TwoViewNet (ResNet18)
 drag-and-drop, size      multipart   1. EXIF fix, rotate to portrait      loaded once at startup
 checks, previews                     2. OpenCV auto-crop to the card  ──▶ CPU inference ~120 ms
 grade label + 1-10   ◀── JSON ────   3. resize + normalise                (2 threads)
 scale, cropped views                 4. clamp to 1-10, timing, version
                                     /api/health  (model state, version)
                                     /*  serves the built React app
```

- **Frontend** (`frontend/`): React 18 + Vite. Drag-and-drop upload slots, client-side size checks, a result card showing the grade, where the score sits on the 1-10 scale, and the cropped images the model actually saw, so users can tell when a bad crop is the problem.
- **API** (`image_analysis/app.py`): Flask under gunicorn. Validates uploads (both sides required, 10 MB per photo, JSON errors for unreadable files), preprocesses, runs the model, and returns the grade with inference time and model version. Weights load once at startup instead of on the first request.
- **Packaging** (`Dockerfile`): a multi-stage build. Node builds the React app, then a slim Python image with CPU-only PyTorch serves both the API and the static files from one process. Trained weights live in a separate Hugging Face model repo and are pulled at build time, so the code repo stays small.
- **CI/CD** (`.github/workflows/`): every push and PR runs ruff, the pytest suite (API, preprocessing and model tests, with the network stubbed out), a production frontend build, and a Docker build plus container smoke test. When CI passes on `main`, the deploy workflow builds the image, pushes it to GitHub Container Registry and rolls it out to Azure Container Apps.

### Run locally

```bash
# Production-style: build the UI once, Flask serves it
cd frontend && npm ci && npm run build && cd ..
python image_analysis/app.py            # http://127.0.0.1:5000

# Or with hot reload: Flask on :5000, Vite dev server on :5173 proxies /api to it
python image_analysis/app.py
cd frontend && npm run dev
```

### Auto-crop

Uploads work with full slab photos (not just tightly-cropped scans), since uploads first go through an auto-crop step.

**Auto-crop, and a bug found along the way:** uploaded photos are cropped to the card's rectangular boundary with OpenCV before resizing, using Canny edge detection and contour finding, so a user doesn't have to manually crop out slab plastic, PSA label bars, or background. The first version silently failed on slab photos with dark backgrounds: it used `RETR_EXTERNAL`, which only returns outermost contours, so it matched the photo's own outer border instead of the card's boundary nested inside it, then fell back to the un-cropped image without any indication something had gone wrong. This caused true PSA 10s to be scored as low as 4-6. Debugging it (dumping candidate contours with their area and aspect ratio) showed the fix: switch to `RETR_TREE` so nested contours are considered, add an upper bound on contour area to reject near-full-image matches, and lower the Canny thresholds to pick up fainter edges against dark backgrounds. After the fix, predictions on the same test photos moved much closer to their known grades. This is a good example of a silent-fallback bug: it never errored, it just quietly did nothing, which made it easy to mistake for a model-accuracy problem rather than a preprocessing bug.

**Known remaining limitation:** even with cropping, predictions are less reliable on card styles the model saw little of (for example, Japanese-exclusive holo foils), and on phone photos versus the dataset's flatbed-style scans in general. See Limitations.

## Limitations

- **Grades 2-3 remain weak** (89 and 177 training cards respectively), with high MAE and low exact accuracy. This is close to a small-data problem for those two classes specifically.
- **Grades 4-5 are moderate**, correct within one grade 57-69% of the time but rarely exact.
- **Validation metrics are noisy across epochs**, making single-checkpoint selection somewhat unstable.
- **Cards of the same design appear many times** in the data. The split is by individual card, not by card design, so the model may partly learn "this specific card design is usually graded X" rather than purely reading condition.
- **Domain shift on real-world photos:** informal testing on out-of-distribution card styles (modern Japanese holo full-arts, cards photographed rather than scanned) shows meaningfully larger errors than the reported test-set metrics, even after the auto-crop fix. The model likely doesn't generalize as well beyond the scan style and card eras that dominate the training set.
- **Data is skewed toward modern Pokemon cards**, so the model may not generalize to other trading card types or eras.

## Project organization

Built from the [Cookiecutter Data Science](https://cookiecutter-data-science.drivendata.org/) template.

```
├── .github/workflows
│   ├── ci.yml          <- lint, tests, frontend build, Docker build + smoke test
│   └── deploy.yml      <- build image, push to ghcr.io, update the Azure Container App
├── data
│   ├── raw/            <- downloaded shards and metadata.csv (not in git)
│   ├── interim/images/ <- resized card images (not in git)
│   └── processed/      <- index.csv with card IDs, grades and splits
├── frontend/           <- React + Vite web interface
├── image_analysis
│   ├── app.py          <- Flask API: upload handling, auto-crop, inference; serves the UI
│   ├── dataset.py      <- download, cache and split the data
│   └── modeling
│       ├── train.py    <- train the two-view ResNet18 (plain or class-weighted)
│       └── evaluate.py <- per-grade metrics and confusion matrix
├── models/             <- trained weights (not in git; hosted on Hugging Face)
├── reports/            <- per-grade CSVs and figures used in this README
├── scripts/
│   └── upload_model.py <- publish the checkpoint to a Hugging Face model repo
├── tests/              <- pytest suite for the API, preprocessing and model
├── Dockerfile
├── pyproject.toml
├── requirements.txt         <- full training environment
└── requirements-deploy.txt  <- slim set for the hosted app
```

## Setup

Requires Python 3.10 or newer. Developed on Python 3.12, which AMD's Windows ROCm PyTorch build requires.

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux:        source .venv/bin/activate
```

Install PyTorch first for your hardware (see [pytorch.org](https://pytorch.org/get-started/locally/)), then the other requirements:

```bash
pip install -r requirements.txt
pip install huggingface_hub pillow pandas matplotlib scikit-learn opencv-python flask
```

**AMD GPU on Windows:** trained on a Radeon RX 9070 XT using AMD's ROCm PyTorch wheels, following [AMD's install guide](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/windows/install-pytorch.html). Install those wheels before the other packages, since a plain `pip install torch` gives a CPU-only build. The code also runs on CPU, only much more slowly.

## Usage

```bash
# 1. Download all 8 shards (~26,000 cards), cache resized images, build the train/val/test index
python image_analysis/dataset.py 8

# 2. Train for N epochs, with class weighting (recommended; see Results)
python image_analysis/modeling/train.py 10 weighted

# 3. Per-grade metrics and confusion matrix on the test split
python -m image_analysis.modeling.evaluate full_weighted

# 4. Try it on your own card photos (see Web app > Run locally)
python image_analysis/app.py

# Tests and lint
python -m pytest tests
make lint
```

## Deployment

The app runs on **Azure Container Apps**, which scales to zero when idle and wakes on the next request. The image is stored in GitHub Container Registry and the trained weights in a public Hugging Face model repo, pulled in at build time.

```
push to main ─▶ CI (lint, tests, builds) ─▶ deploy.yml: build image ─▶ ghcr.io ─▶ az containerapp update
```

One-time setup (PowerShell, with the Azure CLI):

```powershell
# 1. Publish the weights (once per retrain)
python scripts/upload_model.py <hf-username>/card-grader

# 2. Resource group and Container Apps environment
az login
az extension add --name containerapp --upgrade
az provider register --namespace Microsoft.App
az provider register --namespace Microsoft.OperationalInsights
az group create -n card-grader-rg -l canadacentral
az containerapp env create -n card-grader-env -g card-grader-rg -l canadacentral

# 3. After the first deploy run has pushed the image (and the GHCR package is public)
az containerapp create -n card-grader -g card-grader-rg --environment card-grader-env `
  --image ghcr.io/dtang555/card-grade-estimation:latest `
  --target-port 7860 --ingress external --cpu 1 --memory 2Gi --min-replicas 0 --max-replicas 1

# 4. Credentials that let GitHub Actions update only this resource group
$sub = az account show --query id -o tsv
az ad sp create-for-rbac --name gh-card-grader --role contributor `
  --scopes /subscriptions/$sub/resourceGroups/card-grader-rg --json-auth
```

Save the JSON from step 4 as the repository secret `AZURE_CREDENTIALS`. From then on, every push to `main` that passes CI builds a new image and rolls it out. Because the app scales to zero, the first request after an idle period takes longer while a container starts and loads the model.

## Roadmap

- [ ] Resolve grades 2-3 weakness: try oversampling, stronger weighting, or additional data for these classes specifically
- [ ] Investigate validation noise and a more stable checkpoint-selection rule (e.g. averaging over the last few epochs) before revisiting the lower-LR/augmentation experiment
- [ ] Split by card design, not just card ID, to rule out design leakage
- [ ] Try ordinal regression/classification instead of plain regression
- [x] Add tests and a GitHub Actions workflow for linting and tests
- [ ] Collect opt-in user feedback ("what grade did it actually get?") to measure real-world photo accuracy

## Author

[dtang555](https://github.com/dtang555)

## License

MIT. See [LICENSE](LICENSE).
