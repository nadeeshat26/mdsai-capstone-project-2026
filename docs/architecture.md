# Architecture

End-to-end pipeline for filtering empty camera-trap frames. Heavy stages (data preparation,
training, test scoring) run on Google Colab from a code bundle; quantisation analysis,
benchmarks, the batch filter and the dashboard run on a laptop CPU. Dashed = evaluated but not
deployed.

```mermaid
flowchart LR
    subgraph DATA["Data (Steps 1-3)"]
        A["CCT20 archives<br/>LILA BC, ~6 GB"] --> B["download + verify<br/>sizes, sha256"]
        B --> C["metadata table<br/>label rule, re-split cis_val,<br/>bursts (seq_id), IR night"]
        B --> D["letterbox cache<br/>224 / 96 px JPEG"]
        C --> P[("metadata.parquet")]
    end

    subgraph MODELS["Models (Steps 4, 5, 7)"]
        D --> H["HOG 96 px<br/>+ logistic regression"]
        D --> M1["MobileNetV3-Small<br/>frozen / fine-tuned"]
        D --> M2["ResNet-50<br/>fine-tuned"]
        D --> MO["motion features<br/>3-frame differencing"]
        MO --> F["fusion LR: CNN logit + motion<br/>(burst cross-fitting)"]:::nodeploy
        M1 --> F
    end

    subgraph QUANT["Quantisation (Step 8)"]
        M1 --> O["ONNX export"] --> Q["static INT8, blocks 0-4 float<br/>1.85 MB, 4 ms / image"]
        O -.-> QA["QAT / all-layer INT8 /<br/>W8A16 / float16"]:::nodeploy
    end

    subgraph EVAL["Evaluation (Steps 4-9)"]
        S[("per-image scores")]
        T["threshold on cis_val<br/>95% non-empty recall"]
        E["metrics + burst bootstrap CIs<br/>seen/unseen x colour/IR night<br/>paired comparisons"]
        FZ["freeze models + thresholds<br/>final_config.json"] --> TS["test splits, scored once<br/>frame + burst level"]
        S --> T --> E
        T --> FZ
    end
    H --> S
    M1 --> S
    M2 --> S
    F --> S
    Q --> S

    subgraph USE["Use (Steps 6, 10)"]
        IN["folder / uploaded images"] --> CLI["ctfilter filter<br/>same preprocessing as cache"]
        CLI --> K["keep/"]
        CLI --> X["discard/"]
        CLI --> CSV[("decisions.csv")]
        IN --> DB["Streamlit dashboard<br/>threshold slider, metrics,<br/>galleries"]
        CSV --> DB
    end
    Q -- "model.onnx + threshold" --> CLI
    Q --> DB

    classDef nodeploy stroke-dasharray: 5 5
```

## Components

| Stage | Code | Output |
|---|---|---|
| Download / verify | `data/download.py`, `scripts/prepare_data.py --stage download/verify` | archives + manifest on Drive |
| Metadata, labels, bursts, day/night | `data/metadata.py`, `labels.py`, `splits.py`, `bursts.py`, `daynight.py` | `data/processed/metadata.parquet` |
| Image cache | `data/cache.py` (letterbox, JPEG q95) | `img224/`, `img96/` (tars on Drive) |
| HOG baseline | `features/hog.py`, `models/baseline.py`, `scripts/train_baseline.py` | `results/baseline_hog/` |
| CNNs | `models/cnn.py`, `models/train.py`, `data/dataset.py`, `scripts/train_cnn.py` | `results/<run>/` incl. `checkpoints/best.pt` |
| Evaluation | `evaluation/thresholds.py`, `metrics.py`, `bootstrap.py`, `breakdowns.py`, `report.py` | `metrics.csv`, `results/results_table.csv` |
| Model comparison | `evaluation/compare.py`, `scripts/compare_models.py` | `results/comparisons.csv` |
| Batch filter | `cli.py` (`ctfilter filter`) | `keep/`, `discard/`, `decisions.csv`, `filter_info.json` |
| Motion + fusion | `features/motion.py`, `models/hybrid.py`, `scripts/compute_motion.py`, `scripts/train_hybrid.py` | `results/motion/`, `results/hybrid/` |
| Quantisation + benchmark | `models/quantize.py`, `models/qat.py`, `evaluation/efficiency.py`, `scripts/quantize.py`, `train_qat.py`, `benchmark.py` | `results/quant/`, `results/efficiency.csv` |
| Final evaluation | `evaluation/final.py`, `scripts/freeze_final.py`, `evaluate_test.py`, `error_analysis.py`, `analysis/errors.py` | `results/final_config.json`, `results/test/` |
| Dashboard | `review.py`, `app/streamlit_app.py` | interactive review, `decisions.csv` export |

## Key design points
- **One threshold rule:** every model's threshold is the highest score that keeps ≥ 95% of
  non-empty `cis_val` frames; it is applied unchanged to `trans_val` and, once, to the test sets.
- **Same preprocessing in training and use:** the filter calls `data.cache.model_input`, which
  repeats the cache's decode → letterbox → JPEG re-encode, so its scores are on the same scale
  as the validation scores the threshold was chosen on (checked against saved scores on Colab).
- **Uncertainty by burst:** frames of one burst are near-duplicates, so all confidence intervals
  resample whole bursts.
- **Fail safe:** the filter copies (never moves) and sends unreadable files to `keep/`.
