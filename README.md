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
- **Local CPU:** development and tests, model comparison (`scripts/compare_models.py`), the batch filter;
  later fusion, quantisation, latency benchmarks and the dashboard.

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
Threshold and hyperparameters are chosen on `cis_val` (seen cameras, 10 locations) and applied
unchanged to `trans_val` (unseen location: **a single camera**, location 125, with 61 empty
frames; `trans_test` has 9 unseen cameras); test sets are untouched until the final evaluation. "Empty removed"
is the share of empty frames discarded while keeping ≥ 95% of non-empty frames on `cis_val`;
brackets are 95% bootstrap CIs resampled by burst. Full table: [`results/results_table.csv`](results/results_table.csv).

| Model | Split | Recall (non-empty kept) | Empty removed | PR-AUC (empty) |
|---|---|---|---|---|
| HOG + logistic regression | cis_val (seen) | 0.950 | 0.290 [0.235, 0.350] | 0.597 |
| HOG + logistic regression | trans_val (unseen) | 0.917 | 0.361 [0.189, 0.544] | 0.134 |
| MobileNetV3-Small, frozen backbone | cis_val (seen) | 0.950 | 0.419 [0.350, 0.493] | 0.674 |
| MobileNetV3-Small, frozen backbone | trans_val (unseen) | 0.972 | 0.328 [0.188, 0.514] | 0.425 |
| MobileNetV3-Small, fine-tuned | cis_val (seen) | 0.950 | 0.404 [0.335, 0.469] | 0.705 |
| MobileNetV3-Small, fine-tuned | trans_val (unseen) | 0.980 | 0.311 [0.154, 0.492] | 0.240 |
| ResNet-50, fine-tuned | cis_val (seen) | 0.950 | 0.417 [0.351, 0.482] | 0.735 |
| ResNet-50, fine-tuned | trans_val (unseen) | 0.919 | 0.525 [0.345, 0.706] | 0.255 |

Differences below are paired burst-bootstrap 95% CIs of model minus HOG (same resamples for both
models, each at its own threshold), from [`results/comparisons.csv`](results/comparisons.csv)
(`python scripts/compare_models.py --config configs/compare.yaml`).

- **Seen cameras:** all three CNNs remove 12–13 percentage points more empty frames than HOG at
  the same 95% recall (e.g. MobileNet frozen +0.129 [0.078, 0.180]); the three CNNs are not
  significantly different from each other on this metric.
- **Unseen camera (`trans_val`):** at the threshold carried over from `cis_val`, the MobileNets keep
  significantly more animals than HOG (recall +0.055 [0.032, 0.079] frozen, +0.062 [0.042, 0.085]
  fine-tuned) while removing a similar share of empties (differences not significant, 61 empties).
  ResNet-50 removes more empties (0.525) but keeps 5–6 pp fewer animals than the MobileNets
  (recall 0.919; 0.837 on colour frames). The frozen MobileNet ranks this camera's frames best
  (PR-AUC empty 0.425 vs HOG 0.134, +0.290 [0.105, 0.465]).
- **Night (IR):** on seen cameras fine-tuning helps at night (empty removed +0.110 [0.038, 0.187]
  fine-tuned MobileNet, +0.082 ResNet-50 vs HOG) but the frozen ImageNet backbone does not
  (+0.004 [−0.041, 0.044]); its gain is all in colour frames (+0.250). At the unseen camera only
  12 IR-night empties exist: HOG, MobileNet frozen and ResNet-50 remove none, MobileNet fine-tuned 3.
- `cis_val` is used for early stopping/C, threshold and reporting, so its numbers are optimistic
  for every model; the test sets (final step) give unbiased estimates.

Details: [`results/baseline_hog/`](results/baseline_hog/), [`results/mobilenet_fe/`](results/mobilenet_fe/),
[`results/mobilenet_ft/`](results/mobilenet_ft/), [`results/resnet50_ft/`](results/resnet50_ft/);
training curves in `results/figures/cnn_*_history.png`.

### Motion fusion (Step 7)
Motion features come from frame differencing within a burst (`features/motion.py`; masks checked
on train bursts in [`results/figures/motion_train_examples.png`](results/figures/motion_train_examples.png)).
Fusion = logistic regression on the CNN logit + motion features + `has_motion`, fitted with
5-fold cross-fitting by burst on `cis_val` (threshold and `cis_val` numbers from out-of-fold
scores) and refitted on all of `cis_val` for `trans_val`. Paired CIs (model − CNN alone) from
[`results/comparisons_hybrid.csv`](results/comparisons_hybrid.csv).

| Model | cis_val empty removed | cis_val multi-frame | trans_val recall | trans_val empty removed | trans_val PR-AUC (empty) |
|---|---|---|---|---|---|
| Motion only | 0.127 | 0.020 | 0.998 | 0.377 | 0.426 |
| MobileNet frozen | 0.419 | 0.377 | 0.972 | 0.328 | 0.425 |
| MobileNet frozen + motion | 0.386 | 0.320 | 0.990 | 0.328 | 0.488 |
| MobileNet fine-tuned | 0.404 | 0.386 | 0.980 | 0.311 | 0.240 |
| MobileNet fine-tuned + motion | 0.396 | 0.348 | 0.986 | 0.361 | 0.397 |
| ResNet-50 | 0.417 | 0.388 | 0.919 | 0.525 | 0.255 |
| ResNet-50 + motion | 0.380 | 0.327 | 0.954 | 0.426 | 0.363 |

- **Motion does not improve the CNNs on seen cameras.** Empty removed falls by 0.8–3.6 pp
  overall and by 3.8–6.1 pp on multi-frame frames (all three CIs below zero there); PR-AUC
  (threshold-free) is unchanged (differences −0.011 to +0.007, n.s.).
- **Why:** half of the colour empty frames contain motion too (wind, shadows — whatever
  triggered the camera): 50% of colour empties vs 67% of colour animal frames have any change.
  At night empties are mostly still (16% vs 62%), and there motion helps the frozen MobileNet
  (+2.9 pp empty removed [0.7, 6.1]) but costs 9.1 pp in colour frames; one global model and
  threshold cannot use both.
- **Motion alone** removes only 2% of empties on multi-frame frames: what it removes overall is
  mostly single-frame frames, i.e. the `has_motion` indicator, which is tied to the label by how
  CCT20 was assembled (single-frame frames are sequences with missing frames: 33% of `trans_val`
  empties vs 0.06% of its animal frames).
- **Unseen camera:** with motion the CNNs keep more animals at the carried-over threshold
  (recall +0.7 to +3.5 pp, CIs > 0) and rank better (PR-AUC empty +0.06 to +0.16), but most of
  that comes from `has_motion` alone; motion beyond the indicator is significant only for
  ResNet-50 (+0.046 [0.013, 0.083]). Empty-removed differences are not significant (61 empties).
- **Conclusion for RQ1 (validation):** motion fusion is not carried forward as the deployed model;
  the CNN alone goes to quantisation (Step 8). The fusion models stay frozen as they are and are
  reported once on the test sets (Step 9) to answer RQ1.

### Quantisation and CPU efficiency (Step 8)
ONNX export + ONNX Runtime quantisation (`models/quantize.py`, `models/qat.py`); every
quantised model gets its own threshold on `cis_val`. Latency: laptop i7-1355U, batch 1,
1 thread, median of 300 runs after 20 warm-up runs (`scripts/benchmark.py`,
[`results/efficiency.csv`](results/efficiency.csv)); paired CIs vs the FP32 ONNX model from
[`results/comparisons_quant.csv`](results/comparisons_quant.csv).

| Model (MobileNet frozen = fe) | Size (MB) | vs FP32 | Latency (ms) | cis_val empty removed | Loss (pp) | trans_val recall | Criteria |
|---|---|---|---|---|---|---|---|
| FP32 (ONNX) | 6.09 | 1.00× | 4.9 | 0.419 | — | 0.972 | — |
| **INT8 mixed: blocks 0–4 float (PTQ)** | **1.85** | **0.30×** | **4.1** | **0.433** | **−1.4** [−3.4, 0.4] | 0.960 | **all met** |
| INT8, all layers (PTQ) | 1.85 | 0.30× | 5.2 | 0.040 | 37.8 | 0.995 | ✗ accuracy |
| INT8 QAT v1 (all layers) | 1.83 | 0.30× | 5.1 | 0.324 | 9.5 [4.3, 14.3] | 0.967 | ✗ accuracy |
| INT8 QAT v2 (blocks 0–4 float, learned ranges) | 1.85 | 0.30× | 4.0 | 0.358 | 6.0 [1.1, 10.9] | 0.989 | ✗ accuracy |
| W8A16 (16-bit activations) | 1.85 | 0.30× | 15.2 | 0.392 | 2.6 | 0.978 | met (computed in float) |
| Dynamic INT8 (FC layers only) | 4.33 | 0.71× | 4.8 | 0.417 | 0.2 | 0.972 | ✗ size |
| Float16 | 3.07 | 0.50× | 14.7 | 0.415 | 0.4 | 0.973 | ✗ size |
| ResNet-50 INT8 (PTQ) | 24.0 | 0.26× | 52.3 | 0.425 | −0.8 | 0.891 | ✗ latency (28.8 ms at 4 threads) |

Criteria: size ≤ ⅓ of FP32, ≤ 3 pp loss on the primary metric, < 50 ms per image. Fine-tuned
MobileNet: INT8 mixed 0.398 vs 0.404 FP32 (0.6 pp loss, all criteria met).

- **Plain post-training INT8 collapses MobileNetV3** (both MobileNets, also with 7-bit
  weights). The cause is a few early layers: quantising *only* the stem conv drops agreement
  with FP32 to r = 0.27 (fe) / 0.10 (ft), block 1 to 0.58 / 0.13, block 4 to 0.87 / 0.90, while
  every block from 5 on stays ≥ 0.99 (label-free, train images,
  `results/quant/mobilenet_*_sensitivity.csv`). Per-tensor 8-bit activations cannot represent
  the early tensors (stem output ±67 feeding hard-swish, which bends in [−3, 3]).
- **Deployed: INT8 mixed precision.** The first five blocks (16 of 54 layers, 1.6% of the
  weights) stay float, everything else is INT8 with percentile-calibrated ranges. No
  retraining; 3.3× smaller and 17% faster than FP32 (the float early layers avoid
  quantise / dequantise steps at high resolution). No measurable accuracy change on `cis_val`
  (empty removed +1.4 pp [−0.4, 3.4], PR-AUC +0.002 [−0.008, 0.011]). At the unseen camera its
  scores drift a little: recall −1.2 pp [−2.1, −0.4] (0.960) and more empties removed
  (+21 pp, 61 empties).
- **QAT did not beat it.** Quantisation-aware training (exact simulation of ORT's INT8
  arithmetic; ORT file vs simulation r ≈ 0.997) recovered PR-AUC but not the 95%-recall
  metric: −7.4 pp [−12.9, −2.1] vs the mixed PTQ model with the same float layers.
- **ResNet-50 quantises well** (ReLU network: −0.8 pp) but is 13× slower than the MobileNet.
- An ONNX run folder works directly with the batch filter:
  `ctfilter filter --model results/quant/mobilenet_fe_static_int8_mixed ...`. On the 60-image
  demo sample it keeps all 40 animals and discards 11 of 20 empties in 1.6 s (PyTorch FP32:
  8 of 20, 5.7 s).

![Accuracy vs latency](results/figures/efficiency_tradeoff.png)

## Batch filter
Sort a folder of images into `keep/` and `discard/` with a trained model (CPU by default):

```bash
ctfilter filter --input path/to/images --output path/to/filtered --model results/mobilenet_fe
```

- `--model` is a training run folder; the architecture, image size and preprocessing come from
  its `config.json`, the weights from `checkpoints/best.pt` (git-ignored: copy it from Drive
  `MyDrive/ctfilter/results/<run>/checkpoints/`), and the threshold from `run_info.json`.
  `--threshold <logit>` overrides it (lower = keep more). A quantised run folder with a
  `model.onnx` (e.g. `results/quant/mobilenet_fe_static_int8_mixed`, the deployed INT8 model)
  runs with ONNX Runtime on CPU instead, with its own threshold.
- Images are **copied** (input untouched), keeping sub-folder paths. `decisions.csv` lists
  `file, score, decision`; `filter_info.json` records model, threshold and counts. Unreadable
  files get decision `error` and go to `keep/`. Re-running into the same folder needs `--force`.
- Preprocessing repeats the training cache exactly (`data.cache.model_input`), so scores match
  the validation scores the threshold was chosen on; `scripts/check_filter.py` verifies this on
  original validation images (Colab cell 6a): on 261 `trans_val` images (all 61 empties + 200
  animals) the largest score difference was 5.9e-05 (GPU training vs CPU filter) and no
  keep/discard decision changed, for all three CNNs.
- A small demo folder (40 animals + 20 empties from unseen cameras, with `labels.csv`) is made
  by `scripts/make_sample.py` (Colab cell 6b) and goes in `data/sample/` (git-ignored).
  With `results/mobilenet_fe` it keeps all 40 animals and discards 8 of the 20 empties
  (none of the 4 IR-night empties), in 5.7 s on a laptop CPU.

Pipeline diagram: [`docs/architecture.md`](docs/architecture.md).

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
