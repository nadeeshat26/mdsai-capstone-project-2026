# Efficient Empty-Frame Filtering for Wildlife Camera Traps

MDSAI Capstone 2026. Classifies each camera-trap image as **non-empty (keep)** or **empty (discard)**
on the Caltech Camera Traps-20 (CCT20) benchmark, with small CPU-friendly models.

**Operating objective:** maximise the share of empty frames removed (specificity) while keeping
**≥ 95% of non-empty frames** (sensitivity ≥ 0.95). The threshold is chosen on validation data
only and applied unchanged to the test sets.

## Research questions
- **RQ1:** How much do transfer-learned CNNs improve over a HOG baseline, and does motion fusion help further?
- **RQ2:** How large is the performance drop at unseen locations and at night?
- **RQ3:** How much accuracy does an INT8-quantised model lose against full precision?

## Label rule
An image is **non-empty (label 1)** if it has any annotation whose category is not `empty`;
otherwise it is **empty (label 0)**.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
# CPU-only torch wheels for local use:
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install -e .
pytest
```

Python 3.10–3.12 supported. On Google Colab use `requirements-colab.txt` (keeps Colab's CUDA torch).

## Where things run
- **Google Colab:** data download, preparation and EDA (via `notebooks/colab_runner.ipynb`), and CNN training.
  Colab runs the same `scripts/` entry points from a zipped copy of the code; processed data and results live on
  Google Drive (see `docs/decisions.md`).
- **Local CPU:** development and tests; later the HOG baseline, fusion, quantisation, latency benchmarks, CLI and dashboard.

## Data and EDA findings
CCT20: 57,864 images from 20 cameras. Bursts come from `seq_id`; IR night frames are tagged by near-identical
colour channels. Full analysis: [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb), figures in
[`results/figures/`](results/figures/).

- **Empty frames are the minority** (6.9% overall; 3.3% of train after re-splitting `cis_val`, because the
  official train split has no empties). Class weighting must up-weight *empty*.
  ([figure](results/figures/eda_class_balance_split.png))
- **Empty share varies 1.6%–22.2% by camera**, so a model can learn the camera instead of the animal; unseen
  (trans) locations are essential. ([figure](results/figures/eda_class_balance_location.png))
- **Night is a shortcut risk:** 65% of non-empty frames are IR night vs 39% of empties.
  ([figure](results/figures/eda_daynight_by_class.png))
- **Animals are small:** the median box covers 2.6% of the frame; 9.9% cover under 1% (about 10×10 px at 96 px).
  ([figure](results/figures/eda_bbox_size.png))
- **Bursts:** mostly 3 frames; 9.2% of images are single-frame bursts (no motion signal); only 2 bursts mix
  empty and animal frames. ([figure](results/figures/eda_burst_length.png))
- **Sharpness tracks lighting, not class:** within the same lighting, empty and non-empty frames are equally
  sharp; the blurriest well-lit frames show fogged lenses and headlight haze.
  ([figure](results/figures/eda_blur.png))

## Validation results
Threshold and hyperparameters are chosen on `cis_val` (seen cameras) and applied unchanged to
`trans_val` (unseen cameras); test sets are untouched until the final evaluation. "Empty removed"
is the share of empty frames discarded while keeping ≥ 95% of non-empty frames on `cis_val`;
brackets are 95% bootstrap CIs resampled by burst. Full table: [`results/results_table.csv`](results/results_table.csv).

| Model | Split | Recall (non-empty kept) | Empty removed | PR-AUC (empty) |
|---|---|---|---|---|
| HOG + logistic regression | cis_val (seen) | 0.950 | 0.290 [0.235, 0.350] | 0.597 |
| HOG + logistic regression | trans_val (unseen) | 0.917 | 0.361 [0.189, 0.544] | 0.134 |

At unseen cameras the fixed threshold keeps only 91.7% of animals, and at IR night there the
baseline removes none of the 12 empty frames. Details: [`results/baseline_hog/`](results/baseline_hog/).


```
configs/        YAML configs (no hard-coded paths)
src/ctfilter/   package: data, features, models, evaluation, utils, cli
scripts/        thin entry points
notebooks/      EDA, error analysis, Colab training launcher
app/            Streamlit review dashboard
tests/          pytest
docs/           architecture, decisions, reproducibility checklist
data/           raw/ and processed/ (git-ignored)
results/        per-run outputs and figures
```

## Status
Work in progress — see the progress tracker in `CLAUDE.md`.
