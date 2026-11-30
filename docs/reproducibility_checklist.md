# Reproducibility checklist

Everything needed to reproduce the results, and where it is recorded. Every run writes its
config, code version (git commit, or `BUNDLE_INFO.json` on Colab), seed, hardware and library
versions and metrics to `results/<run>/` (`config.json`, `run_info.json`, `metrics.csv/json`).

## Dependencies and versions
- [x] **Python 3.10–3.12**; packages pinned in `requirements.txt` (torch 2.4.1, torchvision
  0.19.1, numpy 1.26.4, pandas 2.2.3, scikit-learn 1.5.2, scikit-image 0.24.0, OpenCV 4.10,
  ONNX 1.17, ONNX Runtime 1.19.2, Streamlit 1.39, pytest 8.3, ruff 0.7). Installable package:
  `pip install -e .` (`pyproject.toml`; entry point `ctfilter`).
- [x] **Colab** keeps its preinstalled stack and adds only `requirements-colab.txt` (onnx,
  onnxruntime); the exact versions used are stored in every Colab run's `run_info.json`
  (`hardware.libraries`). Colab sessions in this project: Python 3.13, torch 2.14, ORT 1.32.
- [x] **Known version sensitivities** (handled, see `docs/decisions.md`): ORT's static-quantisation
  tool and percentile calibrator change between versions (INT8 graphs are built by our own QDQ
  builder); ORT's u8×s8 kernels need 7-bit weights on x86 CPUs without VNNI.
- [x] **No LLM APIs**, no paid services.

## Hardware
- [x] **Training / scoring:** Google Colab free tier, Tesla T4 (16 GB), 2 vCPU Xeon (no VNNI).
- [x] **CPU benchmark and demo:** laptop Intel Core i7-1355U (12 threads, AVX-VNNI), Linux;
  latency at a fixed thread count (1 and 4), batch 1, 20 warm-up + 300 timed runs, median
  (`configs/benchmark.yaml`, `results/efficiency.json` records the CPU and threads).
- [x] Device-agnostic code (CUDA → MPS → CPU); scoring always in float32.

## Seeds and determinism
- [x] **Seed 42 everywhere** (`ctfilter.utils.seed.set_seed`: Python, NumPy, torch, cuDNN
  deterministic flags); per-epoch data-loader seeds derived from it; bootstrap resamples seeded.
- [x] Remaining non-determinism: GPU kernels (scores reproduce to ~1e-5; checked: batch filter
  on CPU vs Colab GPU scores max |diff| 5.9e-05, 0 decision flips; Step 9 re-scores `trans_val`
  and requires |diff| ≤ 1e-3 before scoring the test sets).

## Data access
- [x] **Caltech Camera Traps-20 (CCT20), LILA BC:** https://lila.science/datasets/caltech-camera-traps
  (images ~6 GB downsized to ≤ 1,024 px, and the CCT20 split metadata). Exact download URLs in
  `configs/data.yaml`; `scripts/prepare_data.py --stage download` resumes and logs sizes;
  sha256 of the archives in the Drive manifest (images `50d0e46d…`, annotations `e31d0162…`).
- [x] `--stage verify` fails loudly if split sizes or files differ (57,864 / 57,864 present).
- [x] Data, caches and weights are git-ignored; the deployed INT8 model (1.85 MB) is tracked.

## Splits and labels
- [x] **Label rule:** non-empty (1) if any annotation's category is not `empty`, else empty (0)
  (vehicles count as non-empty and are flagged). Humans are not a CCT20 class: frames showing
  only people are labelled empty.
- [x] **Official CCT20 splits** with one documented change: `train` has no empty images, so
  `cis_val` is re-split 50/50 by burst (stratified, seed 42); final train 15,296 (498 empty),
  `cis_val` 1,741 (497 empty), `trans_val` 1,725 (61 empty, a single camera), `cis_test` 15,827,
  `trans_test` 23,275. No burst spans two splits.
- [x] Bursts from `seq_id` (timestamp fallback, 3 s gap, implemented and tested, not needed).
- [x] Thresholds chosen on `cis_val` only (≥ 95% non-empty recall); test splits refused by
  every script except Step 9, which scores them once after freezing (`results/final_config.json`).
- [x] **Test-set results (Step 9).**
  - Models frozen 2026-11-29 20:00 UTC (`results/final_config.json`, sha256 per weight file).
  - Scored once from 2026-11-30 04:14 UTC (`results/test/runs.jsonl`, no `--force`).
  - Each model reproduced its saved `trans_val` scores first: max |diff| 8.4e-05 for the
    CNNs, 0 for ONNX and HOG.
  - Fusion models were saved with scikit-learn 1.5.2 and loaded with 1.6.1 on Colab
    (`InconsistentVersionWarning`); their check matched to 2e-15.
  - The report is re-run locally from the saved scores
    (`evaluate_test.py report`, 1,000 burst-bootstrap resamples).

## Preprocessing
- [x] Letterbox resize (long side, black padding, no crop) to 224 px (CNNs, motion) and 96 px
  (HOG), JPEG q95 cache; the batch filter repeats this exactly (`data.cache.model_input`).
- [x] **Decode depends on the largest cache size.** JPEGs are decoded with `draft()` at 2× the
  largest cache size, so the 96 px cache is only identical when it is built together with
  224 px (the default `[224, 96]`). The batch filter repeats this via `model_input(...,
  cache_sizes)`. This was found by the Step 11 clean run.
- [x] IR night: mean absolute channel difference < 2.0 (bimodal, validated on sample grids);
  `is_lowlight` = colour and mean brightness < 60.
- [x] ImageNet normalisation; training augmentation: RandomResizedCrop (area 0.7–1.0),
  horizontal flip 0.5, brightness / contrast ±0.2.
- [x] Motion: 3-frame differencing on the 224 px cache, Gaussian blur σ 1.5, brightness
  normalised to mean 128 (gain ≤ 4), threshold 20, 3×3 opening, overlay strips masked
  (top 7%, bottom 4%) — `configs/motion.yaml`.

## Hyperparameters
- [x] **HOG baseline:** 96 px grey, 9 orientations, 8×8 cells, 2×2 blocks (L2-Hys) →
  standardise → logistic regression, `class_weight="balanced"`, C from
  {1e-5 … 1} on `cis_val` (picked 1e-4) — `configs/baseline.yaml`.
- [x] **CNNs:** same budget for all: ≤ 20 epochs, early stopping on `cis_val` PR-AUC (empty)
  with patience 5, batch 64, AdamW (weight decay 0.01, none on biases / norms), 1 warm-up epoch
  then cosine decay, BCE with `pos_weight` = n_empty / n_non_empty, AMP on GPU. Learning rate:
  1e-3 (frozen MobileNet), 3e-4 (fine-tuned MobileNet, ResNet-50) — `configs/cnn_base.yaml` +
  per-model configs.
- [x] **Fusion:** logistic regression (C = 1, balanced) on CNN logit + log motion features +
  `has_motion`; 5-fold burst-grouped cross-fitting on `cis_val` — `configs/hybrid.yaml`.
- [x] **Quantisation:** 500 train images for calibration, 200 disjoint train images for
  fidelity; deployed model: static INT8 with blocks 0–4 float, percentile 99.99 ranges, 7-bit
  per-channel weights, uint8 activations, final layer float — `configs/quant.yaml`.

## Architectures
- [x] MobileNetV3-Small and ResNet-50 (torchvision, ImageNet weights), single-logit head
  (`models/cnn.py`); frozen-backbone and full fine-tuning variants.
- [x] ONNX opset 17 export (TorchScript exporter), checked against PyTorch (max |diff| ≤ 1e-3).

## Evaluation
- [x] Primary metric: share of empty frames removed at ≥ 95% non-empty recall (threshold from
  `cis_val`, applied unchanged elsewhere); PR-AUC (empty positive), precision, recall.
- [x] 95% CIs by burst bootstrap (1,000 resamples); paired burst bootstrap for model
  comparisons (same resamples, each model at its own threshold).
- [x] Breakdowns: seen / unseen cameras, colour / IR night, colour-flash cameras excluded.

## Re-running
- [x] Every stage is one command with a YAML config (README); Colab via
  `notebooks/colab_runner.ipynb` + code bundle (`scripts/make_colab_bundle.py`); tests:
  `pytest` (171 tests), lint: `ruff check .`.
- [x] **Clean run, laptop (2026-11-30):**
  - Fresh clone of `HEAD` into a new folder and a new Python 3.10 virtual environment.
  - Followed only the README Quick start.
  - Install worked (torch 2.4.1+cpu, ONNX Runtime 1.19.2, Streamlit 1.39).
  - `pytest`: all tests passed.
  - `ctfilter filter` on `data/sample` printed exactly the README line (keep 49, discard 11).
  - The dashboard started, and its default page showed 40 of 40 animals kept and 11 of 20
    empty frames discarded, no exceptions.
- [x] **Clean run, fresh Colab session (2026-11-30, `colab_runner.ipynb` Section 11):**
  - Cloned from GitHub; installed; `pytest`: 170 passed, 1 skipped (dashboard test, Streamlit
    is not on Colab).
  - Dataset downloaded again from LILA: both archives match the original size and sha256.
  - Verify, cache and table rebuilt: all 57,864 images, with identical splits, labels, bursts
    and night / low-light tags (channel_diff difference 0.0).
  - HOG baseline trained and evaluated: same C (1e-4), same threshold (−0.7452), per-image
    scores identical (max |diff| 0.0, 0 decision flips), metrics identical
    (`scripts/check_clean_run.py`: CLEAN RUN: PASS).
  - The first attempt failed only because the clean-run config built just the 96 px cache
    (see Preprocessing above). It was fixed and re-run.
