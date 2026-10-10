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
- **Local CPU:** data preparation, EDA, HOG baseline, motion features, fusion, quantisation, latency benchmarks, CLI, dashboard.
- **Google Colab (T4):** CNN training only, via `notebooks/colab_train.ipynb`, which calls the same `scripts/` entry points.

## Repository layout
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
