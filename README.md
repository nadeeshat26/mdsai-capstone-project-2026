# Efficient Empty-Frame Filtering for Wildlife Camera Traps

MDSAI Capstone 2026. Classifies each camera-trap image as **non-empty (keep)** or **empty
(discard)** on the Caltech Camera Traps-20 (CCT20) benchmark, with small models that run on a
laptop CPU.

**Status:** final release `v1.0-final`. A fresh clone and a fresh dataset download reproduce
the results exactly ([reproducibility checklist](docs/reproducibility_checklist.md)).

**Objective:** remove as many empty frames as possible while keeping **at least 95% of the
frames with animals**. The decision threshold is chosen on validation data only and applied
unchanged to the test sets.

**Research questions**
- **RQ1:** How much do transfer-learned CNNs improve over a HOG baseline, and does motion
  fusion help further?
- **RQ2:** How large is the performance drop at unseen locations and at night?
- **RQ3:** How much accuracy does an INT8-quantised model lose against full precision?

**Deployed model:** MobileNetV3-Small, INT8 quantised: 1.85 MB, 4 ms per image on a laptop CPU, with
no loss in ranking quality against the full-precision model.

**On the test sets** (used once, after freezing the models), keeping a whole burst when any of its
frames passes the threshold:
- seen cameras: **95.8%** of animal frames kept, **46%** of empty frames removed;
- unseen cameras: **96.1%** of animal frames kept, **24%** of empty frames removed.

See [Results](#results) and [Limitations](#limitations).

## Quick start (CPU only, about 10 minutes, no dataset download)
The repository contains the deployed model (`results/quant/mobilenet_fe_static_int8_mixed/`)
and 60 demo images with labels (`data/sample/`), so everything below works straight after
cloning.

**1. Install** (Python 3.10, 3.11 or 3.12):

```bash
git clone https://github.com/nadeeshat26/mdsai-capstone-project-2026.git
cd mdsai-capstone-project-2026
python3 -m venv .venv                # Windows: py -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install -e .
```

**2. Run the tests** (about 3 minutes, synthetic data):

```bash
pytest
```

Expected: all tests pass (171).

**3. Open the dashboard:**

```bash
streamlit run app/streamlit_app.py
```

The browser opens http://localhost:8501 (open it by hand if not). With the default settings it
scores the 60 demo images: **40 of 40 animals kept, 11 of 20 empty frames discarded**, about
20 ms per image. Move the threshold slider to trade animals kept against empties removed,
browse the kept and discarded images (wrong decisions are marked ⚠️), filter by day / IR night,
or upload your own images in the sidebar.

**4. Run the batch filter** (copies images into `keep/` and `discard/`):

```bash
ctfilter filter --input data/sample --output data/sample_out \
    --model results/quant/mobilenet_fe_static_int8_mixed
```

Expected: `60 images: keep 49, discard 11, error 0 (threshold -0.9517, ...)` and
`data/sample_out/decisions.csv` (file, score, decision).

*Troubleshooting:* `ctfilter: command not found` → activate the virtual environment and run
`pip install -e .`; port 8501 busy → add `--server.port 8502`; re-running the filter into the
same output folder → add `--force`.

## How it works

```
CCT20 images ─► letterbox cache (224 / 96 px) ─► HOG + logistic regression   (baseline)
                                               ├► MobileNetV3-Small / ResNet-50 (transfer learning)
                                               └► motion features + fusion      (evaluated, not deployed)
scores ─► threshold on validation (≥ 95% animals kept) ─► INT8 model ─► batch filter / dashboard
```

Full diagram: [`docs/architecture.md`](docs/architecture.md). Key choices:

- **Label rule:** an image is non-empty (1) if it has any annotation whose category is not
  `empty`, otherwise empty (0). CCT20 has no human class, so frames showing only people are
  labelled empty.
- **Splits:** the official CCT20 splits, except that the official training split has no empty
  images, so `cis_val` is split 50/50 by burst and one half joins training.
- **Images are letterboxed** (resized and padded, never cropped) so animals at the edge stay
  visible; the filter repeats exactly the same preprocessing.
- **One threshold rule:** each model's threshold keeps 95% of animal frames on `cis_val` and is
  applied unchanged everywhere else.
- **Confidence intervals resample whole bursts** (frames of one trigger are near-duplicates).
- **Test sets used once:** models and thresholds are frozen first (`results/final_config.json`,
  with file hashes) and scored once.

## Data
CCT20 ([LILA BC](https://lila.science/datasets/caltech-camera-traps)): 57,864 images from 20
cameras. *cis* = cameras seen in training, *trans* = unseen cameras.

| Split | Images | Empty | Cameras |
|---|---|---|---|
| train | 15,296 | 498 | seen |
| cis_val | 1,741 | 497 | seen |
| trans_val | 1,725 | 61 | 1 unseen |
| cis_test | 15,827 | — | seen |
| trans_test | 23,275 | — | 9 unseen |

Findings from the exploratory analysis ([`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb),
figures in `results/figures/eda_*.png`):
- Empty frames are the minority (6.9%), and their share varies from 1.6% to 22% by camera, so a
  model can learn the camera instead of the animal.
- 65% of animal frames are infrared night images vs 39% of empty frames (shortcut risk).
- Animals are small: the median bounding box covers 2.6% of the image.
- Most bursts have 3 frames; 9% of images are single frames (no motion signal).

## Results
Primary metric: **empty frames removed** while keeping ≥ 95% of animal frames (threshold from
`cis_val`). Brackets: 95% bootstrap confidence intervals (resampling bursts).

### Validation (RQ1)

| Model | cis_val: empty removed | trans_val: animals kept | trans_val: empty removed |
|---|---|---|---|
| HOG + logistic regression | 0.290 [0.235, 0.350] | 0.917 | 0.361 |
| MobileNetV3-Small, frozen backbone | 0.419 [0.350, 0.493] | 0.972 | 0.328 |
| MobileNetV3-Small, fine-tuned | 0.404 [0.335, 0.469] | 0.980 | 0.311 |
| ResNet-50, fine-tuned | 0.417 [0.351, 0.482] | 0.919 | 0.525 |

- All CNNs remove 12–13 percentage points more empty frames than HOG on seen cameras
  (paired CIs exclude 0); the CNNs do not differ significantly from each other.
- At the unseen camera the MobileNets keep 5–6 pp more animals than HOG; ResNet-50 removes more
  empties but keeps only 92% of animals.
- **Motion fusion does not help:** adding frame-differencing features to the CNN lowers empty
  removal on seen cameras by 1–4 pp (by 4–6 pp on multi-frame bursts). Wind and shadows move in
  half of the colour empty frames, so motion does not separate the classes.
- Full tables: `results/results_table.csv`, `results/comparisons*.csv`.

### Quantisation and CPU speed (RQ3)
Laptop CPU (Intel i7-1355U), 1 thread, batch 1, median of 300 runs. Targets: INT8 file ≤ ⅓
of full precision, ≤ 3 pp accuracy loss, < 50 ms per image.

| Model | Size | Latency | cis_val: empty removed | Targets |
|---|---|---|---|---|
| MobileNet full precision (ONNX) | 6.09 MB | 4.9 ms | 0.419 | — |
| **MobileNet INT8, first 5 blocks float (deployed)** | **1.85 MB** | **4.1 ms** | **0.433** (+1.4 pp [−0.4, 3.4]) | **all met** |
| MobileNet INT8, all layers | 1.85 MB | 5.2 ms | 0.040 | ✗ accuracy |
| MobileNet INT8, quantisation-aware training | 1.85 MB | 4.0 ms | 0.358 | ✗ accuracy |
| ResNet-50 INT8 | 24.0 MB | 52.3 ms | 0.425 | ✗ latency |

- Plain INT8 breaks MobileNetV3: the first few layers produce values that 8-bit numbers cannot
  represent precisely enough. Keeping the first five blocks in full precision (1.6% of the
  weights) removes the loss, without retraining, and is faster than the full-precision model.
- Quantisation-aware training did not reach the same accuracy at the 95% operating point.

![Accuracy vs latency](results/figures/efficiency_tradeoff.png)

### Test sets (RQ1–RQ3)
- **Test sets:** `cis_test` has 15,827 images from seen cameras; `trans_test` has 23,275 images
  from 9 unseen cameras. Empty frames are 7.5% of each.
- **Scored once:** models and thresholds were frozen first (`results/final_config.json`, with
  file hashes). Before scoring, each model had to reproduce its saved validation scores.
- **Full write-up:** [`results/summary.md`](results/summary.md). All tables:
  `results/test/summary_tables.md`.

| Model | cis_test: animals kept | cis_test: empty removed | trans_test: animals kept | trans_test: empty removed |
|---|---|---|---|---|
| HOG + logistic regression | 91.7% | 32.0% [27.6, 36.0] | 76.6% | 41.1% |
| MobileNetV3, frozen backbone | 95.0% | 46.7% [41.9, 51.4] | 95.6% | 21.5% |
| ResNet-50, fine-tuned | 95.7% | 48.9% [43.9, 53.7] | 95.9% | 24.7% |
| CNN + motion fusion (MobileNet) | 96.8% | 38.9% | 97.7% | 17.4% |
| **Deployed INT8 MobileNet, per frame** | 94.3% | 49.2% [44.2, 53.9] | 94.2% | 26.6% [23.6, 29.7] |
| **Deployed INT8 MobileNet, per burst** | **95.8%** | **46.4%** [41.3, 51.2] | **96.1%** | **23.6%** [20.6, 26.7] |

**RQ1: CNNs vs HOG, and motion fusion**
- At seen cameras, CNNs remove 15–17 pp more empty frames than HOG and also keep more animals.
- At unseen cameras, HOG's threshold breaks down: it keeps only 77% of animals.
- CNNs roughly double the ranking quality (PR-AUC) on both test sets.
- Motion fusion keeps slightly more animals but removes 1–8 pp fewer empty frames, so it does
  not improve the filter.

**RQ2: unseen cameras and night**
- Recall holds at unseen cameras, but the share of empty frames removed falls from 49% to 27%.
- IR night is the hardest condition: 19% of night empty frames are removed at seen cameras, and
  only 4% at unseen ones.

**RQ3: INT8 vs full precision**
- Ranking quality is unchanged (PR-AUC within 0.01).
- Within that, the deployed INT8 model's threshold is a little more aggressive: +2.5 / +5.1 pp
  empty frames removed, −0.7 / −1.4 pp animals kept.
- The fully quantised MobileNetV3 collapses on test too (4% / 0.5% of empty frames removed).

**Success criteria**
- **Size, speed and INT8 loss are met:** 0.30× size, 4.1 ms per image, no accuracy loss.
- **95% of animals kept is met with the burst rule:** 95.8% and 96.1%, CIs above 95%.
- **Per frame it is missed narrowly:** 94.3% and 94.2%.

**Most missed animals** are squirrels (30% missed) and birds (18%), mostly in daytime colour
frames, plus animals so close to the lens that they are blurred.

Error galleries: `results/figures/test_errors_*.png`, `notebooks/02_error_analysis.ipynb`.

![Missed animals by likely cause](results/figures/test_errors_mobilenet_fe_static_int8_mixed_missed_animal.png)

### Limitations
- **IR night at unseen cameras is almost unsolved.** About 4% of those empty frames are removed,
  and colour frames carry most of the missed animals.
- **Little data for choosing the threshold.**
  - The threshold comes from `cis_val`, which has 1,244 animal frames.
  - Unseen cameras were represented on validation by a single camera.
  - Frame-level recall on test came out 0.7 pp under the target.
- **Empty frames are only 7.5% of CCT20.** At 95% recall, the discard pile still contains more
  animal frames than empty ones, so it should be spot-checked. The filter pays off most on
  cameras with many empty triggers (wind, vegetation).
- **"Empty" means "no animal".** CCT20 has no human class, so frames with only people are
  labelled empty. Vehicles count as non-empty.

## Using the filter and the dashboard
**Batch filter** — `ctfilter filter --input <folder> --output <folder> --model <run folder>
[--threshold <logit>]`:
- Images are **copied**, never moved; `decisions.csv` lists file, score and decision; unreadable
  files are reported as `error` and copied to `keep/`.
- The threshold defaults to the model's validation threshold; a lower value keeps more images.
- Decisions are **per image**, because a plain folder has no burst information. The burst rule
  in the test results used the dataset's sequence IDs.
- `--model` accepts the deployed INT8 folder (in the repository) or a PyTorch training run folder
  (its `checkpoints/best.pt` is not in the repository because of its size).

**Dashboard** — `streamlit run app/streamlit_app.py`:
- Score a folder, upload images, or open the output of a `ctfilter filter` run.
- Live threshold slider; with a `labels.csv` (columns `file`, `label`) it shows animals kept,
  empty frames removed, precision and a confusion matrix.
- Galleries of kept and discarded images, day / IR-night and camera filters, CSV download.

![Dashboard](results/figures/app_review_discarded.png)

## Reproducing all results
The full pipeline downloads the CCT20 dataset (about 6 GB) and trains the CNNs on a GPU. It was
run on **Google Colab (free T4)** with [`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb):
build the code bundle with `python scripts/make_colab_bundle.py`, upload it to
`MyDrive/ctfilter/`, and run the notebook's sections in order (they use the
`configs/*_colab.yaml` configs: same settings, Colab paths). Locally, use the plain configs:

| Stage | Command |
|---|---|
| Data | `python scripts/prepare_data.py --config configs/data.yaml --stage download` (then `verify`, `cache`, `table`) |
| Exploratory analysis | `python scripts/run_eda.py --config configs/data.yaml` |
| HOG baseline | `python scripts/train_baseline.py --config configs/baseline.yaml` |
| CNNs (GPU) | `python scripts/train_cnn.py --config configs/mobilenet_fe.yaml` (also `mobilenet_ft.yaml`, `resnet50.yaml`) |
| Model comparison | `python scripts/compare_models.py --config configs/compare.yaml` |
| Motion fusion | `python scripts/compute_motion.py --config configs/motion.yaml`, then `python scripts/train_hybrid.py --config configs/hybrid.yaml` |
| Quantisation | `python scripts/quantize.py --config configs/quant.yaml`, `python scripts/train_qat.py --config configs/quant.yaml --variants qat qat2` |
| CPU benchmark | `python scripts/benchmark.py` |
| Test evaluation | `python scripts/freeze_final.py --config configs/final.yaml`, `python scripts/compute_motion.py --config configs/motion_test.yaml --allow-test`, `python scripts/evaluate_test.py score --config configs/final.yaml`, `python scripts/evaluate_test.py report --config configs/final.yaml`, `python scripts/error_analysis.py --config configs/final.yaml` |
| Clean-run check (fresh Colab) | `notebooks/colab_runner.ipynb` Section 11: clone from GitHub, download the data, rebuild cache and table, train the HOG baseline, then `python scripts/check_clean_run.py` compares everything with the original outputs (`configs/cleanrun_colab.yaml`) |

Every run writes its config, code version, seed, hardware and metrics to `results/<run>/`.
Seeds (42), library versions, hardware and hyperparameters:
[`docs/reproducibility_checklist.md`](docs/reproducibility_checklist.md).

## Repository layout

```
app/            Streamlit dashboard
configs/        YAML configs (one per stage; *_colab.yaml = Colab paths)
data/sample/    60 demo images + labels.csv (the dataset itself is downloaded, not stored)
docs/           architecture diagram, reproducibility checklist
notebooks/      01_eda, 02_error_analysis, colab_runner
results/        metrics, comparisons, figures; deployed INT8 model in results/quant/
scripts/        one entry point per stage
src/ctfilter/   package: data, features, models, evaluation, analysis, cli, review
tests/          pytest suite
```

## Data licence and citation
CCT20 images and annotations: LILA BC, Community Data License Agreement – Permissive 1.0
(https://cdla.dev/permissive-1-0/). Please cite: Sara Beery, Grant Van Horn, Pietro Perona.
*Recognition in Terra Incognita.* ECCV 2018.
