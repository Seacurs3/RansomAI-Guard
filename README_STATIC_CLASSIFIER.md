# RansomGuard - Static Classifier Experiments

This document covers the **research / training side** of the project: how the
four malware classifiers shipped with RansomGuard were trained on the
EMBER2024 corpus, how to reproduce the numbers in
`Static Testing Results/model_comparison.csv`, and how to retrain on your own
hardware.

For the runtime email gateway that *consumes* these models, see
**`README_EMAIL_GATEWAY.md`**.

---

## 1. What is being compared

Four classifiers are trained on identical EMBER2024 thrember v3 vectors
(2,568-dim float32) and benchmarked head-to-head:

| Model         | Strength                                                  | Output file                              |
|---------------|-----------------------------------------------------------|------------------------------------------|
| LightGBM      | Best AUC / accuracy in the comparison                     | `models/lightgbm_classifier.txt`         |
| XGBoost       | Independent gradient-boosting baseline                    | `models/xgboost_classifier.ubj`          |
| CatBoost      | Fastest inference + smallest model (gateway default)      | `models/catboost_classifier.cbm`         |
| Random Forest | Bagging baseline (`modules/ml_classifier.py`)             | `models/ransomware_classifier.pkl` + `models/feature_scaler.pkl` |

Headline numbers from `Static Testing Results/model_comparison.csv`
(720,000 test samples, EMBER2024 `X_test.dat`):

| Model         | Accuracy | Throughput (samples/sec) | Model size |
|---------------|----------|--------------------------|------------|
| LightGBM      | 0.9895   | 244,033                  | 13.5 MB    |
| XGBoost       | 0.9886   | 101,141                  | 9.4 MB     |
| CatBoost      | 0.9803   | 304,486                  | 2.1 MB     |
| Random Forest | 0.9808   |  64,718                  | 394.8 MB   |

Full methodology lives in **`Static Testing Results/methodology.md`** -
that file is the canonical reference for sampling, splits, hyperparameters,
and graph definitions.

---

## 2. Prerequisites

* Linux + Python 3.8+ (same machine that runs the gateway is fine)
* `./setup.sh` already run once (creates `venv/` and installs every Python
  dependency, including `optuna`, `xgboost`, `catboost`, `lightgbm`, `shap`,
  `matplotlib`, `thrember`).
* EMBER2024 dataset on disk. Either let `setup.sh` download it from
  HuggingFace (`joyce8/EMBER2024`) into `data/ember2024/`, or supply your
  own path via `--ember-dir`. The minimum useful subset is Win32
  (~28.6 GB); the full dataset is ~57 GB.

A 30 GB RAM machine is the documented target; the scripts compute a runtime
sample cap (~1.4M-2M samples) to fit a 28 GB budget. Pass `--max-samples` to
override.

## 3. One-shot install

```bash
cd RansomAI-Guard-main
./setup.sh
```

This is the same installer used by the email gateway - it provisions the
venv used by **all** experiment scripts. The venv is auto-activated by
`run_static_experiments.sh`, so you do not need to `source` it manually.

## 4. Run the experiments

Everything is wrapped in `run_static_experiments.sh`. Each sub-command
activates `venv/` and shells out to the matching Python script under
`Static Model Training/` or `Static Testing Results/`.

```bash
# No EMBER2024 needed - sanity check on synthetic data (~30 s)
./run_static_experiments.sh demo

# Train one classifier on real data (default model: catboost)
./run_static_experiments.sh train --model catboost --ember-dir data/ember2024
./run_static_experiments.sh train --model lightgbm --ember-dir data/ember2024
./run_static_experiments.sh train --model xgboost  --ember-dir data/ember2024
./run_static_experiments.sh train --model rf       --ember-dir data/ember2024

# Train all four with the published Optuna-tuned hyperparameters
./run_static_experiments.sh train-all --ember-dir data/ember2024

# Run the Optuna search (rewrites results/best_params.json)
./run_static_experiments.sh tune --ember-dir data/ember2024

# Benchmark every model that exists in models/ on the EMBER2024 test memmap
./run_static_experiments.sh compare --ember-dir data/ember2024

# Regenerate ROC / PR / confusion / SHAP / throughput plots
./run_static_experiments.sh graphs --ember-dir data/ember2024

# Full pipeline (long): tune -> train-all -> compare -> graphs
./run_static_experiments.sh all --ember-dir data/ember2024
```

Pass-through flags are forwarded verbatim to the underlying script. For
example, to do a quick smoke-test of `compare`:

```bash
./run_static_experiments.sh compare --max-test-samples 100000
```

## 5. Outputs

```
models/
  lightgbm_classifier.txt         # LightGBM booster
  xgboost_classifier.ubj          # XGBoost booster (binary format)
  catboost_classifier.cbm         # CatBoost model (shipped pretrained)
  ransomware_classifier.pkl       # Random Forest
  feature_scaler.pkl              # StandardScaler for RF
  *_meta.json                     # accuracy + label info per model

Static Testing Results/
  model_comparison.csv            # per-model accuracy / throughput / size
  training_summary.json           # per-model AUC / F1 / precision / recall
  best_params_optimized.json      # Optuna-tuned hyperparameters
  methodology.md                  # canonical methodology + formulas
  graphs/
    roc_curve.png
    precision_recall_curve.png
    confusion_matrices.png
    training_curves.png
    throughput_vs_accuracy.png
    training_time.png
    shap_catboost.png
    shap_lightgbm.png
    shap_xgboost.png
    shap_randomforest.png
  *.log                           # raw stdout from each run
```

## 6. Underlying scripts

If you would rather skip the wrapper and call the scripts directly (e.g. for
debugging or custom flags), each one is self-contained:

| Script                                            | Purpose                                                                   |
|---------------------------------------------------|---------------------------------------------------------------------------|
| `Static Model Training/train_catboost.py`         | Single-model train (CatBoost). 80/20 stratified split.                    |
| `Static Model Training/train_lightgbm.py`         | Single-model train (LightGBM).                                            |
| `Static Model Training/train_xgboost.py`          | Single-model train (XGBoost).                                             |
| `Static Model Training/train_model.py`            | Single-model train (Random Forest).                                       |
| `Static Model Training/optuna_tune.py`            | TPE hyperparameter search (30 trials/model by default).                   |
| `Static Model Training/train_full_optimized.py`   | All-four train pipeline with shared 28 GB memory budget.                  |
| `Static Model Training/tune_and_retrain.py`       | Older tune+chunked-retrain pipeline (memory-streaming variant).           |
| `Static Testing Results/compare_models.py`        | Load every trained model and benchmark on EMBER2024 test memmap.          |
| `Static Testing Results/generate_model_graphs.py` | Publication-quality plots (ROC, PR, confusion, SHAP, throughput).         |
| `Static Testing Results/generate_plots.py`        | Older single-shot plotter; equivalent results.                            |

All scripts accept `--ember-dir <path>` and `--max-samples N` (training) or
`--max-test-samples N` (comparison). Use `--demo` on the trainers to skip
the dataset entirely and run on 500 synthetic samples.

## 7. Reproducibility

Every random operation in the pipeline is seeded with `seed=42`. Given the
same EMBER2024 `.dat` files and the same seed, running

```bash
./run_static_experiments.sh train-all --ember-dir data/ember2024
./run_static_experiments.sh compare   --ember-dir data/ember2024
```

reproduces the splits and the numbers in
`Static Testing Results/model_comparison.csv` exactly. The full procedure -
sampling, chunked loading, per-model memory tricks, evaluation formulas -
is documented in `Static Testing Results/methodology.md`.

## 8. Memory tips

| Scenario                              | What to do                                              |
|---------------------------------------|---------------------------------------------------------|
| <16 GB RAM                            | `--max-samples 400000` (and `--max-test-samples 100000` for compare) |
| 16-30 GB RAM                          | Default - 1.4M-2M samples, fits in 28 GB                |
| >32 GB RAM                            | `--max-samples 3000000` to include the full pool        |
| Only want a smoke test                | `./run_static_experiments.sh demo`                      |

## 9. Promoting a model to the gateway

The gateway loads the CatBoost model at the path configured in
`config.py`:

```python
CATBOOST_MODEL_PATH = os.path.join(MODELS_DIR, 'catboost_classifier.cbm')
```

To swap in a freshly trained model, just overwrite that file
(`run_static_experiments.sh train --model catboost ...` writes there
directly) and restart `./run_gateway.sh`. The LightGBM and Random Forest
paths in `config.py` (`LIGHTGBM_MODEL_PATH`, `ML_MODEL_PATH`) follow the
same pattern; flip the classifier choice in `EmailGatewayMain.py` if you
want the gateway to use a different model.
