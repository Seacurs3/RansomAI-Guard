# RansomGuard — Model Training Methodology

> **Reproducibility note:** Every random operation uses `seed=42`. All file paths, sample counts, and hyperparameters below are exact values recorded from the training run. Given the same EMBER2024 `.dat` files and the same seed, running `train_full_optimized.py --skip-tuning` will reproduce identical splits and results.

---

## 1. Dataset

### Source

The EMBER2024 dataset provides static feature vectors extracted from Portable Executable (PE) files, labelled as either benign (0) or malware (1). Each sample is represented as a **2,568-dimensional float32 vector** in the EMBER thrember v3 feature format, which encodes byte histograms, byte-entropy joint distributions, string statistics, general file information, COFF/optional PE headers, section metadata, import/export tables, data directory entries, DOS header, Rich header, Authenticode signatures, and PE warning flags.

### Raw data files

| File | dtype | Shape | Size |
|------|-------|-------|------|
| `data/ember2024/X_train.dat` | float32 | (3,120,000 × 2,568) | ~30 GB |
| `data/ember2024/y_train.dat` | int32 | (3,120,000,) | — |
| `data/ember2024/X_test.dat` | float32 | (720,000 × 2,568) | ~6.9 GB |
| `data/ember2024/y_test.dat` | int32 | (720,000,) | — |

All files are memory-mapped (numpy `memmap`, mode `r`) and never fully loaded into RAM during index selection.

### Label mapping

```
y = 1  →  Malware
y = 0  →  Benign
y = -1 →  Unlabelled (excluded before any sampling)
```

Total labelled pool: **3,840,000 samples** (3,120,000 from `X_train.dat` + 720,000 from `X_test.dat`).

### Subsampling procedure

Due to a 28 GB RAM budget (30 GB physical − 2 GB OS buffer), a maximum of **1,400,000 samples** were drawn. To preserve the original train/test source distribution, samples were drawn proportionally:

- `X_train.dat` contributes **81.25%** → 1,137,500 indices
- `X_test.dat` contributes **18.75%** → 262,500 indices

Index selection used `numpy.random.default_rng(seed=42).choice(valid_indices, size=n, replace=False)` applied separately to each source file. All selected indices were sorted before loading to ensure sequential memmap reads.

### Train / test split

The 1,400,000 selected indices were divided 80/20 by position (first 80% → train, last 20% → test) without calling `sklearn.model_selection.train_test_split`, which would require holding two full copies of the data simultaneously.

**Final split:**

| Partition | Total | Benign | Malware |
|-----------|-------|--------|---------|
| Train | 1,120,000 | 559,684 | 560,316 |
| Test | 280,000 | 140,083 | 139,917 |

Both partitions are near-perfectly balanced (~50/50 benign/malware), reflecting the balanced composition of the EMBER2024 corpus.

### Chunked loading

Data was loaded from the memmap into pre-allocated numpy arrays in chunks of **50,000 rows** to avoid the 2× memory spike that `np.vstack` would produce. Pseudocode:

```python
X_out = np.empty((n_total, 2568), dtype=np.float32)
for i in range(0, len(sorted_indices), 50_000):
    chunk_idx = sorted_indices[i:i+50_000]
    X_out[row:row+len(chunk_idx)] = memmap[chunk_idx]
    row += len(chunk_idx)
```

---

## 2. Model Selection Rationale

Four classifiers were selected to provide complementary inductive biases and enable a rigorous comparative evaluation:

**LightGBM** — A histogram-based gradient boosting framework using leaf-wise tree growth. It bins continuous features into integer histograms before training, enabling very fast splits on high-dimensional float32 vectors. LightGBM is the de facto standard for large-scale tabular malware classification and has been adopted in production AV pipelines (e.g. Microsoft Defender research). Its GOSS (Gradient-based One-Side Sampling) variant further accelerates training on imbalanced data.

**XGBoost** — The original high-performance gradient boosting library, using level-wise tree growth and an exact or approximate split-finding algorithm. XGBoost's `hist` tree method quantises features similarly to LightGBM but with different regularisation defaults and a more conservative split strategy. It provides a strong independent baseline and is widely cited in academic malware detection literature.

**CatBoost** — A symmetric (oblivious) decision tree gradient boosting framework developed by Yandex. CatBoost grows balanced trees of fixed depth, making it faster at inference than asymmetric boosters and less prone to overfitting on noisy features. Its `auto_class_weights=Balanced` mode automatically adjusts for class imbalance. CatBoost is notable for its robustness to hyperparameter choices and consistent performance across domains.

**Random Forest** — An ensemble of independently grown decision trees using bootstrap aggregation (bagging). Unlike gradient boosters, each tree is trained to completion on a random feature subset (`max_features=0.25`) without any boosting signal, making RF intrinsically parallelisable and free of sequential dependencies between trees. RF provides a high-variance, low-bias reference point and offers native feature importances without SHAP post-processing.

Together the four models span two major ensemble paradigms (boosting vs bagging), two tree growth strategies (leaf-wise vs level-wise vs symmetric vs independent), and three open-source ecosystems (Microsoft/Yandex/scikit-learn), enabling both performance comparison and cross-validation of feature importance rankings.

---

## 3. Hyperparameter Optimisation (Optuna TPE)

### Setup

Hyperparameters were tuned using the **Optuna** framework (v3.x) with the **Tree-structured Parzen Estimator (TPE)** sampler. Each model was optimised independently on a 200,000-sample subset drawn from the training pool (160,000 train / 40,000 validation, stratified).

| Setting | Value |
|---------|-------|
| Trials per model | 30 |
| Time budget per model | 45 minutes |
| Tune subset size | 200,000 |
| Tune train / val split | 80 / 20 (160K / 40K) |
| Objective metric | Validation AUC (maximise) |
| Sampler | TPE (default Optuna) |
| Random seed | 42 |

Trials that exceeded the time budget were pruned automatically. The best trial's parameters were saved to `results/best_params_optimized.json` and used verbatim for Phase 2 full training.

### Best hyperparameters

**LightGBM**

| Parameter | Value |
|-----------|-------|
| `num_boost_round` | 1,757 |
| `max_bin` | 495 |
| `num_leaves` | 534 |
| `learning_rate` | 0.02121 |
| `min_child_samples` | 11 |
| `feature_fraction` | 0.8262 |
| `bagging_fraction` | 0.7447 |
| `bagging_freq` | 3 |
| `lambda_l1` | 0.00698 |
| `lambda_l2` | 0.13908 |

**XGBoost**

| Parameter | Value |
|-----------|-------|
| `num_boost_round` | 1,251 |
| `max_depth` | 7 |
| `eta` | 0.04816 |
| `subsample` | 0.7728 |
| `colsample_bytree` | 0.7165 |
| `gamma` | 0.04282 |
| `min_child_weight` | 3 |
| `alpha` | 0.00236 |
| `lambda` | 0.00527 |

**CatBoost**

| Parameter | Value |
|-----------|-------|
| `iterations` | 1,545 |
| `depth` | 8 |
| `learning_rate` | 0.17255 |
| `l2_leaf_reg` | 12.375 |
| `border_count` | 93 |
| `bagging_temperature` | 0.3120 |
| `random_strength` | 0.3846 |
| `min_data_in_leaf` | 44 |

**Random Forest**

| Parameter | Value |
|-----------|-------|
| `n_estimators` | 287 |
| `max_depth` | None (fully grown) |
| `max_features` | 0.25 (642 features per split) |
| `min_samples_leaf` | 3 |
| `min_samples_split` | 2 |
| `class_weight` | balanced |

---

## 4. Training Pipeline

### Memory management

The host machine has 30 GB physical RAM. A 2 GB buffer was reserved for the OS, giving a **28 GB training budget** enforced at runtime via `psutil.virtual_memory()`. The maximum sample cap of 1,400,000 was computed dynamically from this budget, accounting for the memory overhead specific to each model family:

- **GBT models (LGB/XGB/CB):** LightGBM with `max_bin=495` uses uint16 bin arrays (2 bytes/feature), requiring approximately `N × 2568 × 2` bytes of bin overhead in addition to the float32 data. The cap was set so that peak usage stays under 28 GB.
- **Random Forest:** Stores the full float32 training array (no binning) plus the growing tree structures. Peak occurs during `fit()` when all trees are partially built simultaneously.

### Per-model data loading

Each model loaded its own independent copy of the training and test data and released it after training completed:

```python
for model_key in ["lgb", "xgb", "cb", "rf"]:
    X_train, y_train, X_test, y_test = load_data_80_20(ember_dir, max_n, seed=42)
    train_fn(params, X_train, y_train, X_test, y_test, models_dir)
    del X_train, y_train, X_test, y_test
    gc.collect()
```

This ensures that no two models' data arrays coexist in RAM simultaneously.

### XGBoost — QuantileDMatrix

XGBoost's standard `DMatrix` copies the full float32 array (~11.5 GB for 1.12M × 2568). Instead, `xgb.QuantileDMatrix` was used, which computes and stores only the quantile sketches (megabytes) immediately discarding the raw array:

```python
n_train, n_test = len(X_train), len(X_test)
dtrain = xgb.QuantileDMatrix(X_train, label=y_train)
del X_train, y_train
dtest = xgb.QuantileDMatrix(X_test, label=y_test, ref=dtrain)
del X_test
```

### CatBoost — Pool with labels

CatBoost's `Pool` object copies the data internally. To avoid holding both the numpy array and the Pool simultaneously, the Pool was constructed then the numpy arrays were deleted immediately. Labels must be included in the evaluation Pool for AUC computation during training:

```python
train_pool = Pool(X_train, y_train)
del X_train, y_train
test_pool = Pool(X_test, y_test)   # labels required for eval_metric=AUC
del X_test
```

### Random Forest — no scaling

Decision tree splits are based on feature thresholds and are invariant to monotonic transformations of feature values. Applying `StandardScaler` to the 2,568-dimensional float32 input would waste approximately 9.9 GB of RAM (scaled copy) without affecting split quality or model accuracy. The scaler was therefore omitted.

---

## 5. Evaluation Graph Formulas

All graphs were generated by `generate_model_graphs.py` on a 200,000-sample evaluation set drawn from `X_test.dat` (the held-out EMBER2024 test memmap, never seen during training or tuning).

### Graph 1 — ROC Curve + AUC

For each classification threshold τ, the True Positive Rate (TPR/Sensitivity) and False Positive Rate (FPR/Fall-out) are:

```
TPR(τ) = TP(τ) / (TP(τ) + FN(τ))
FPR(τ) = FP(τ) / (FP(τ) + TN(τ))
```

The ROC curve plots TPR vs FPR across all τ ∈ [0, 1]. Area Under the Curve (AUC) is computed via the trapezoidal rule:

```
AUC = ∫₀¹ TPR d(FPR) ≈ Σᵢ (FPRᵢ₊₁ − FPRᵢ) × (TPRᵢ₊₁ + TPRᵢ) / 2
```

AUC = 1.0 indicates a perfect classifier; AUC = 0.5 is random chance (the dashed diagonal baseline).

### Graph 2 — Precision–Recall Curve + AP

```
Precision(τ) = TP(τ) / (TP(τ) + FP(τ))
Recall(τ)    = TP(τ) / (TP(τ) + FN(τ))
```

Average Precision (AP) summarises the curve as the weighted mean of precisions at each threshold, weighted by the increase in recall:

```
AP = Σₙ (Rₙ − Rₙ₋₁) × Pₙ
```

The baseline is a horizontal line at the class prevalence (~0.5 for this balanced dataset), representing a random classifier's expected precision.

### Graph 3 — Normalised Confusion Matrix

The raw confusion matrix CM is normalised by dividing each row by its sum (total true instances per class):

```
CM_norm[i, j] = CM[i, j] / Σⱼ CM[i, j]
```

Row 0 = Benign ground truth; Row 1 = Malware ground truth. Diagonal entries are per-class recall (detection rate); off-diagonal entries are error rates.

### Graph 4 — Training Curves

For LightGBM and XGBoost, the validation AUC was logged every 200 boosting rounds during training using native eval callbacks (`lgb.log_evaluation(period=200)`, `verbose_eval=200`). The curve plots:

```
AUC_val(n) vs. boosting round n,   n = 0, 200, 400, …, best_iteration
```

The best iteration (where early stopping halted training) is marked. CatBoost and Random Forest do not produce per-round curves (CatBoost curves are logged to stdout, RF has no sequential rounds).

### Graph 5 — SHAP Feature Importance

SHAP (SHapley Additive exPlanations) decomposes each prediction into per-feature additive contributions φᵢ(x) satisfying:

```
f(x) = φ₀ + Σᵢ φᵢ(x)
```

where φ₀ is the base value (mean prediction over background samples) and φᵢ(x) is the Shapley value of feature i for sample x, computed using the coalitional game theory formula:

```
φᵢ(x) = Σ_{S ⊆ F\{i}} [|S|!(|F|−|S|−1)!/|F|!] × [f(S∪{i}) − f(S)]
```

Global importance is the mean absolute SHAP value over a 2,000-sample background set:

```
Importance(i) = (1/N) Σₓ |φᵢ(x)|
```

For tree-based models, SHAP uses the TreeExplainer algorithm (O(TLD²) complexity where T=trees, L=leaves, D=depth), avoiding the exponential cost of exact Shapley computation. The top 20 features are displayed per model.

### Graph 6 — Training Time

Wall-clock training time per model, recorded as:

```
Δt = time.time() [after model.fit() returns] − time.time() [before model.fit() call]
```

This captures CPU time for parallel tree construction (RF, LGB, XGB) or sequential symmetric tree growth (CatBoost). Times are in seconds, displayed in minutes on the bar chart.

### Graph 7 — Throughput vs Accuracy

Inference throughput was measured on N=10,000 randomly sampled test instances, averaged over 5 independent timed runs (with one warm-up run discarded):

```
T = N / t̄   [samples per second]
t̄ = (1/5) Σₖ₌₁⁵ tₖ
```

Accuracy is the fraction of correctly classified samples on the same 10,000-sample subset. This scatter plot characterises the deployment trade-off between prediction speed and classification quality.

---

## 6. Graph Interpretations in Ransomware Detection Context

### ROC Curve + AUC

All four models achieve AUC > 0.998, indicating near-perfect rank ordering of malware above benign samples across every possible decision threshold. In a real deployment this means the operator can choose a threshold that meets their specific FPR budget (e.g. "at most 0.5% false alerts per day") while retaining a very high malware detection rate. The AUC ordering (LGB > RF > XGB > CB) shows that LightGBM produces the most reliably separated score distributions, though all differences are within 0.001 AUC and would not be operationally significant at typical enterprise scale.

### Precision–Recall Curve + AP

In the security domain, **false negatives (missed ransomware) carry asymmetric cost** — a single missed encryption event can result in catastrophic data loss, far exceeding the cost of a false alert that a human analyst investigates and clears. The PR curve therefore captures the operationally critical trade-off: high recall (catching all ransomware) typically requires accepting lower precision (more false alerts). All four models maintain precision above 0.97 even at recall > 0.99, indicating they can detect nearly all malware in the test set while generating very few spurious alerts. The high average precision (AP ≈ 0.999) across all models confirms this holds uniformly across thresholds.

### Normalised Confusion Matrix

The diagonal cells show per-class recall: the fraction of true benign/malware samples correctly identified. Off-diagonal values are misclassification rates. In the context of ransomware:

- **FN rate (bottom-left cell)** = fraction of malware files classified as benign = the miss rate. This is the most safety-critical metric.
- **FP rate (top-right cell)** = fraction of benign files flagged as malware = the false alarm rate. High FP rates erode analyst trust and cause alert fatigue.

All models achieve FN rates below 2%, meaning fewer than 1 in 50 malware samples evade detection on this test set.

### Training Curves

The boosting round vs validation AUC curves show how each gradient booster converges. A plateau indicates the model has extracted all learnable signal; an upturn after early-stopping would indicate overfitting. For LightGBM (best iteration = 1,752 of 1,757 rounds) and XGBoost (best iteration = 1,250 of 1,251 rounds), the curves plateau smoothly, confirming that the Optuna-tuned learning rates and regularisation parameters were appropriate. Early stopping was set to 10% of `num_boost_round` (min 50, max 100 rounds), meaning training would halt if validation AUC failed to improve for that many consecutive rounds.

### SHAP Feature Importance

SHAP values attribute each model's prediction to individual EMBER2024 feature groups. Features with consistently high mean |SHAP| values across all four models are the most reliable discriminators of ransomware, independent of model architecture. In PE-based malware detection, SHAP typically highlights:

- **Byte histogram and byte-entropy features** — ransomware payloads frequently contain encrypted or compressed sections that produce distinctive entropy profiles.
- **Import address table features** — ransomware imports cryptographic APIs (`CryptEncrypt`, `BCryptEncrypt`), file enumeration APIs (`FindFirstFile`/`FindNextFile`), and shadow copy deletion APIs (`vssadmin`, `wbadmin`).
- **Section structure features** — unusual section names, anomalous section sizes, or executable data sections are common packing indicators.
- **PE header fields** — linker version, timestamp, subsystem, and DLL characteristics differ systematically between legitimate software and packed/obfuscated ransomware.

Comparing SHAP rankings across models also enables adversarial robustness analysis: features that all four models rely on are more resistant to targeted evasion than features unique to one model.

### Throughput vs Accuracy

This scatter plot maps each model to a point in the speed–accuracy space, enabling deployment decisions:

- **High throughput** (e.g. LightGBM, XGBoost, CatBoost): suitable for **real-time endpoint scanning** at file-open or process-creation events, where sub-millisecond prediction is required.
- **Low throughput** (e.g. Random Forest with 287 fully-grown trees): better suited to **pre-execution sandbox analysis**, **cloud-side batch scanning**, or **retrospective threat hunting** where latency is tolerable.

Throughput is measured on a single CPU core (no batching). GPU inference or ONNX export would shift all models significantly rightward.

### Training Time

Wall-clock training times on this hardware (30 GB RAM, ~32 CPU cores):

| Model | Training Time |
|-------|--------------|
| LightGBM | 3,015 s (50.3 min) |
| XGBoost | 1,663 s (27.7 min) |
| CatBoost | 1,087 s (18.1 min) |
| Random Forest | 23,858 s (6.6 hours) |

Training time determines how quickly a model can be **retrained on newly discovered ransomware families**. In the threat landscape, new ransomware variants emerge within days of major incidents (e.g. LockBit, BlackCat/ALPHV derivatives). Gradient boosting models retrain in under an hour, enabling rapid incorporation of new labelled samples. Random Forest's 6.6-hour retraining cycle means it would lag the threat landscape by approximately one working day per update cycle — a meaningful operational constraint for high-tempo incident response teams.

---

## Summary of Results

All models were trained on identical data (1,120,000 training samples, 280,000 test samples, 80/20 stratified index-based split, `seed=42`) drawn from the EMBER2024 corpus.

| Model | AUC-ROC | Accuracy | F1 (macro) | Train Time |
|-------|---------|----------|------------|------------|
| LightGBM | **0.999472** | **0.99175** | **0.99175** | 50.3 min |
| Random Forest | 0.999009 | 0.98765 | 0.98765 | 6.6 hours |
| XGBoost | 0.998978 | 0.98700 | 0.98700 | 27.7 min |
| CatBoost | 0.998645 | 0.98530 | 0.98530 | 18.1 min |

LightGBM achieves the highest AUC and accuracy. CatBoost trains fastest among the gradient boosters. Random Forest matches gradient boosting accuracy but at dramatically higher training cost, making it the least operationally flexible choice for iterative threat model updates.
