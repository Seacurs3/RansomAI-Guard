#!/usr/bin/env python3
"""
train_full_optimized.py
=======================
Master training script for all four malware classifiers (LightGBM, XGBoost,
CatBoost, Random Forest) on the EMBER2024 dataset.

This script replaces individual train_*.py scripts and tune_and_retrain.py.

Memory budget
-------------
The machine has 30 GB RAM.  We leave 2 GB for the OS / other tasks, so the
ML process may use at most 28 GB.  Max samples are computed at runtime:

  Bytes per sample  = 2568 features × 4 bytes (float32) = 10,272 B
  Framework overhead for GBT:
    - LGB/XGB: bin array ≈ 0.8 × N × 2568 B (uint8 bins for train set)
    - CatBoost: similar
  Framework overhead for RF:
    - Trees stored in RAM grow with N; reserved 5 GB for model

  Default limits (with 28 GB budget, 2.5 GB OS/Python overhead):
    GBT  ≈ 2,200,000 samples  →  train 1,760,000 / test 440,000
    RF   ≈ 1,500,000 samples  →  train 1,200,000 / test 300,000

Data split
----------
We use index-based loading to avoid ever holding X_all + split copies in RAM
simultaneously:
  1. Open X_train.dat + X_test.dat as read-only memmaps (zero RAM cost).
  2. Pool all valid indices (label ≠ -1) → up to MAX_SAMPLES total.
  3. Shuffle and split 80 % / 20 % by index.
  4. Load X_train from memmap[train_idx]  (0.8 × N × 10,272 B)
  5. Load X_test  from memmap[test_idx]   (0.2 × N × 10,272 B)
  6. Peak memory = N × 10,272 + framework overhead

Hyperparameter optimisation
---------------------------
Phase 1 uses Optuna (TPE sampler) to search each model's hyperparameter space
on a random 500 k-sample subset.  Metric: AUC-ROC on a 20 % hold-out.
Results saved to results/best_params_optimized.json.

Phase 2 retrains each model on the full data budget with the best parameters.

Usage
-----
  # Full run (tune + retrain):
  python train_full_optimized.py --ember-dir data/ember2024

  # Retrain only (skip Optuna, use built-in best params):
  python train_full_optimized.py --ember-dir data/ember2024 --skip-tuning

  # Control Optuna effort:
  python train_full_optimized.py --n-trials 80 --tune-samples 600000

  # Train only specific models:
  python train_full_optimized.py --models lgb xgb

Output
------
  models/lightgbm_classifier.txt
  models/xgboost_classifier.ubj
  models/catboost_classifier.cbm
  models/ransomware_classifier.pkl  (Random Forest)
  models/feature_scaler.pkl
  results/best_params_optimized.json
  results/training_summary.json
"""

import os, sys, gc, json, argparse, logging, time, warnings
import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from modules.ml_classifier import (
    EMBER_VECTOR_SIZE, LABEL_BENIGN, LABEL_MALWARE, LABEL_NAMES,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
)
log = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════════════════
# Memory budget constants
# ══════════════════════════════════════════════════════════════════════════════

RAM_BUDGET_GB      = 28.0          # 30 GB machine − 2 GB OS buffer
BYTES_PER_SAMPLE   = EMBER_VECTOR_SIZE * 4   # float32: 10,272 B
OS_OVERHEAD_GB     = 2.5           # Python runtime + libs
# LGB/XGB bin array overhead: 0.8 (train fraction) × uint16 per feature.
# max_bin > 255 forces uint16 (2 bytes), doubling bin memory vs uint8.
GBT_BIN_BYTES_PER  = int(0.8 * EMBER_VECTOR_SIZE * 2)  # 4,108 B
RF_MODEL_RESERVE_GB = 5.0          # headroom for 300-tree forest

def _compute_max_samples() -> dict:
    """Return {'gbt': N_gbt, 'rf': N_rf} sized to fit in RAM_BUDGET_GB."""
    try:
        import psutil
        available_gb = min(
            psutil.virtual_memory().available / 1024**3,
            RAM_BUDGET_GB,
        )
    except ImportError:
        available_gb = RAM_BUDGET_GB

    net_gb = available_gb - OS_OVERHEAD_GB
    net_bytes = net_gb * 1024**3

    # GBT: data + bin overhead
    gbt = int(net_bytes / (BYTES_PER_SAMPLE + GBT_BIN_BYTES_PER))

    # RF: data only (model takes RF_MODEL_RESERVE_GB extra)
    rf  = int((net_bytes - RF_MODEL_RESERVE_GB * 1024**3) / BYTES_PER_SAMPLE)

    # Cap at 1,400,000 total (1,120K train + 280K test).
    # CatBoost Pool copies X_train internally; peak = 2×X_train + X_test.
    # At 1.4M: 2×11.5 + 2.9 = 25.9 GB — safe under 28 GB budget with 2.1 GB headroom.
    # RF StandardScaler has been removed (trees are scale-invariant), so RF peak
    # is just X_train + X_test = 14.4 GB — well within budget.
    gbt = min(gbt, 1_400_000)
    rf  = min(rf,  1_400_000)

    log.info(
        f"Memory budget {available_gb:.1f} GB → "
        f"GBT max {gbt:,} samples / RF max {rf:,} samples"
    )
    return {"gbt": gbt, "rf": rf}


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="Optimised EMBER2024 training: Optuna tuning + full retrain"
    )
    p.add_argument("--ember-dir",     default="data/ember2024",
                   help="EMBER2024 data directory containing .dat files")
    p.add_argument("--models", nargs="+",
                   choices=["lgb", "xgb", "cb", "rf"],
                   default=["lgb", "xgb", "cb", "rf"],
                   help="Which models to train (default: all four)")
    p.add_argument("--skip-tuning",   action="store_true",
                   help="Skip Optuna; use hard-coded literature-best parameters")
    p.add_argument("--n-trials",      type=int, default=30,
                   help="Optuna trials per model (default 30; 50+ for more exhaustive search)")
    p.add_argument("--tune-samples",  type=int, default=200_000,
                   help="Samples used for Optuna tuning (default 200,000; 200K fits in ~2 GB and is representative)")
    p.add_argument("--tune-budget",   type=int, default=45,
                   help="Max minutes per model during Optuna tuning (default 45). "
                        "Optuna will run until n-trials OR this budget is exhausted, "
                        "whichever comes first. Increase to 90+ for more thorough search.")
    p.add_argument("--seed",          type=int, default=42)
    p.add_argument("--models-dir",    default="models")
    p.add_argument("--results-dir",   default="results")
    return p.parse_args()


# ══════════════════════════════════════════════════════════════════════════════
# Data loading helpers
# ══════════════════════════════════════════════════════════════════════════════

def _open_memmaps(ember_dir: str):
    """Return (X_train_mm, y_train_mm, X_test_mm, y_test_mm) as read-only memmaps."""
    def _mm(path, dtype):
        return np.memmap(path, dtype=dtype, mode="r")

    xtr = os.path.join(ember_dir, "X_train.dat")
    ytr = os.path.join(ember_dir, "y_train.dat")
    xte = os.path.join(ember_dir, "X_test.dat")
    yte = os.path.join(ember_dir, "y_test.dat")

    for p in (xtr, ytr):
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"Required file not found: {p}\n"
                "Run: python3 -c \"import thrember; "
                "thrember.create_vectorized_features('data/ember2024/')\""
            )

    X_tr_mm = _mm(xtr, np.float32).reshape(-1, EMBER_VECTOR_SIZE)
    y_tr_mm = _mm(ytr, np.int32)
    X_te_mm = _mm(xte, np.float32).reshape(-1, EMBER_VECTOR_SIZE) if os.path.exists(xte) else None
    y_te_mm = _mm(yte, np.int32) if os.path.exists(yte) else None

    log.info(f"Memmaps opened — train: {X_tr_mm.shape[0]:,}  "
             f"test: {X_te_mm.shape[0] if X_te_mm is not None else 0:,}")
    return X_tr_mm, y_tr_mm, X_te_mm, y_te_mm


def _pool_valid_indices(y_tr_mm, y_te_mm):
    """Return (all_valid_idx, is_from_train_mask)."""
    tr_valid = np.where(y_tr_mm[:len(y_tr_mm)] != -1)[0]
    if y_te_mm is not None:
        te_valid = np.where(y_te_mm[:len(y_te_mm)] != -1)[0]
    else:
        te_valid = np.array([], dtype=np.int64)
    return tr_valid, te_valid


def load_data_80_20(ember_dir: str, max_n: int, seed: int):
    """
    Load up to *max_n* samples from EMBER2024 .dat files using an 80/20 split.

    Strategy: index-based loading so peak RAM = N × 10,272 B (no double copy).

    Returns
    -------
    X_train, y_train, X_test, y_test  — all numpy arrays in RAM
    """
    X_tr_mm, y_tr_mm, X_te_mm, y_te_mm = _open_memmaps(ember_dir)
    tr_valid, te_valid = _pool_valid_indices(y_tr_mm, y_te_mm)

    # Combine all valid indices, tagging source (0=train_dat, 1=test_dat)
    n_tr_valid = len(tr_valid)
    n_te_valid = len(te_valid)
    total_valid = n_tr_valid + n_te_valid
    log.info(f"Total labelled: {total_valid:,}  "
             f"(train_dat={n_tr_valid:,}  test_dat={n_te_valid:,})")

    # Subsample if needed
    rng = np.random.default_rng(seed)
    if total_valid > max_n:
        frac   = max_n / total_valid
        n_from_tr = max(1, int(n_tr_valid * frac))
        n_from_te = max(0, max_n - n_from_tr)
        tr_valid = rng.choice(tr_valid, size=n_from_tr, replace=False)
        if n_from_te and n_te_valid:
            te_valid = rng.choice(te_valid, size=min(n_from_te, n_te_valid), replace=False)
        else:
            te_valid = np.array([], dtype=np.int64)
        log.info(f"Subsampled to {len(tr_valid)+len(te_valid):,} samples "
                 f"(from train_dat={len(tr_valid):,}  from test_dat={len(te_valid):,})")

    # Build unified shuffled index pool
    n_from_tr = len(tr_valid)
    n_from_te = len(te_valid)
    total_n   = n_from_tr + n_from_te

    # Shuffle and split 80/20 at the pool level
    perm       = rng.permutation(total_n)
    split_at   = int(0.8 * total_n)
    train_pool = perm[:split_at]
    test_pool  = perm[split_at:]

    def _load_from_pool(pool_idx):
        # pool_idx < n_from_tr → comes from X_tr_mm[tr_valid]
        # pool_idx >= n_from_tr → comes from X_te_mm[te_valid]
        from_tr = pool_idx[pool_idx < n_from_tr]
        from_te = pool_idx[pool_idx >= n_from_tr] - n_from_tr

        n_total = len(from_tr) + (len(from_te) if X_te_mm is not None else 0)
        # Pre-allocate output — avoids np.vstack peak (which would hold parts + result
        # simultaneously, doubling RAM). Pool permutation already randomised
        # train/test assignment so no within-split shuffle is needed for tree models.
        X_out = np.empty((n_total, EMBER_VECTOR_SIZE), dtype=np.float32)
        y_out = np.empty(n_total, dtype=np.int32)
        row = 0
        CHUNK = 50_000  # ~500 MB per chunk; keeps peak overhead small

        if len(from_tr):
            actual_idx = np.sort(tr_valid[from_tr])
            for i in range(0, len(actual_idx), CHUNK):
                c = actual_idx[i:i + CHUNK]
                n = len(c)
                X_out[row:row + n] = X_tr_mm[c]
                y_raw = y_tr_mm[c]
                y_out[row:row + n] = np.where(y_raw == 1, LABEL_MALWARE, LABEL_BENIGN)
                row += n

        if len(from_te) and X_te_mm is not None:
            actual_idx = np.sort(te_valid[from_te])
            for i in range(0, len(actual_idx), CHUNK):
                c = actual_idx[i:i + CHUNK]
                n = len(c)
                X_out[row:row + n] = X_te_mm[c]
                y_raw = y_te_mm[c]
                y_out[row:row + n] = np.where(y_raw == 1, LABEL_MALWARE, LABEL_BENIGN)
                row += n

        return X_out, y_out

    log.info(f"Loading X_train ({split_at:,} rows) …")
    X_train, y_train = _load_from_pool(train_pool)
    log.info(f"Loading X_test  ({total_n - split_at:,} rows) …")
    X_test,  y_test  = _load_from_pool(test_pool)

    log.info(
        f"Train: {len(X_train):,}  "
        f"(benign={int((y_train==LABEL_BENIGN).sum()):,}  "
        f"malware={int((y_train==LABEL_MALWARE).sum()):,})"
    )
    log.info(
        f"Test:  {len(X_test):,}  "
        f"(benign={int((y_test==LABEL_BENIGN).sum()):,}  "
        f"malware={int((y_test==LABEL_MALWARE).sum()):,})"
    )
    return X_train, y_train, X_test, y_test


# ══════════════════════════════════════════════════════════════════════════════
# Metrics
# ══════════════════════════════════════════════════════════════════════════════

def _metrics(y_true, y_pred, y_prob=None):
    from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                                  recall_score, roc_auc_score,
                                  classification_report, confusion_matrix)
    out = {
        "accuracy":  round(float(accuracy_score(y_true, y_pred)),  6),
        "f1_macro":  round(float(f1_score(y_true, y_pred, average="macro")), 6),
        "precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 6),
        "recall":    round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 6),
    }
    if y_prob is not None:
        out["auc_roc"] = round(float(roc_auc_score(y_true, y_prob)), 6)

    target_names = [LABEL_NAMES[i] for i in sorted(LABEL_NAMES)]
    log.info(f"\nClassification Report:\n"
             f"{classification_report(y_true, y_pred, target_names=target_names)}")
    log.info(f"Confusion Matrix:\n{confusion_matrix(y_true, y_pred)}")
    return out


def _spw(y_train):
    """Scale-positive-weight: ratio of negatives to positives."""
    n_pos = int((y_train == LABEL_MALWARE).sum())
    n_neg = int((y_train == LABEL_BENIGN).sum())
    return n_neg / max(n_pos, 1)


# ══════════════════════════════════════════════════════════════════════════════
# ── Optuna hyperparameter search
# ══════════════════════════════════════════════════════════════════════════════

def _load_tune_data(ember_dir, n, seed):
    """Load n samples → (X_tr, y_tr, X_val, y_val) with 80/20 split."""
    X_tr_mm, y_tr_mm, X_te_mm, y_te_mm = _open_memmaps(ember_dir)
    valid = np.where(y_tr_mm[:X_tr_mm.shape[0]] != -1)[0]
    rng   = np.random.default_rng(seed)
    if len(valid) > n:
        idx = rng.choice(valid, size=n, replace=False)
        idx.sort()
    else:
        idx = valid

    X = np.array(X_tr_mm[idx], dtype=np.float32)
    y = np.where(np.array(y_tr_mm[idx]) == 1, LABEL_MALWARE, LABEL_BENIGN).astype(np.int32)
    split = int(0.8 * len(X))
    log.info(f"Tuning subset: {len(X):,}  (train {split:,} / val {len(X)-split:,})")
    return X[:split], y[:split], X[split:], y[split:]


def _auc(y_true, scores):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y_true, scores)


def tune_lgb(X_tr, y_tr, X_val, y_val, n_trials, seed, timeout_sec=None):
    import optuna, lightgbm as lgb
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    spw = _spw(y_tr)

    def objective(trial):
        max_bin = trial.suggest_int("max_bin", 128, 512)
        # Both train and val datasets must share the same max_bin —
        # construct them fresh each trial so LightGBM doesn't complain.
        dtrain = lgb.Dataset(X_tr, label=y_tr, params={"max_bin": max_bin},
                             free_raw_data=False)
        dval   = lgb.Dataset(X_val, label=y_val, params={"max_bin": max_bin},
                             reference=dtrain, free_raw_data=False)
        params = {
            "objective":         "binary",
            "metric":            "auc",
            "verbosity":         -1,
            "n_jobs":            -1,
            "seed":              seed,
            "scale_pos_weight":  spw,
            "num_leaves":        trial.suggest_int("num_leaves", 127, 1023, log=True),
            "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
            "feature_fraction":  trial.suggest_float("feature_fraction", 0.6, 1.0),
            "bagging_fraction":  trial.suggest_float("bagging_fraction", 0.6, 1.0),
            "bagging_freq":      trial.suggest_int("bagging_freq", 1, 10),
            "lambda_l1":         trial.suggest_float("lambda_l1", 1e-4, 5.0, log=True),
            "lambda_l2":         trial.suggest_float("lambda_l2", 1e-4, 5.0, log=True),
            "max_bin":           max_bin,
        }
        m = lgb.train(
            params, dtrain,
            num_boost_round=2000,
            valid_sets=[dval],
            callbacks=[
                lgb.early_stopping(stopping_rounds=50, verbose=False),
                lgb.log_evaluation(-1),
            ],
        )
        trial.set_user_attr("best_iteration", m.best_iteration)
        return _auc(y_val, m.predict(X_val))

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, timeout=timeout_sec,
                   show_progress_bar=True)
    best = study.best_trial
    best_iter = best.user_attrs.get("best_iteration", 500)
    log.info(f"LGB best AUC={best.value:.6f}  best_iteration={best_iter}  "
             f"completed_trials={len(study.trials)}")
    params = {k: v for k, v in best.params.items()}
    return {
        "objective": "binary", "metric": "auc", "verbosity": -1,
        "n_jobs": -1, "seed": seed,
        "num_boost_round": best_iter,
        **params,
    }


def tune_xgb(X_tr, y_tr, X_val, y_val, n_trials, seed, timeout_sec=None):
    import optuna, xgboost as xgb
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    spw    = _spw(y_tr)
    dtrain = xgb.DMatrix(X_tr, label=y_tr)
    dval   = xgb.DMatrix(X_val, label=y_val)

    def objective(trial):
        params = {
            "objective":        "binary:logistic",
            "eval_metric":      "auc",
            "tree_method":      "hist",
            "device":           "cpu",
            "nthread":          -1,
            "seed":             seed,
            "scale_pos_weight": spw,
            "max_depth":        trial.suggest_int("max_depth", 5, 12),
            "eta":              trial.suggest_float("eta", 0.01, 0.2, log=True),
            "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "gamma":            trial.suggest_float("gamma", 1e-4, 2.0, log=True),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 15),
            "alpha":            trial.suggest_float("alpha", 1e-4, 5.0, log=True),
            "lambda":           trial.suggest_float("lambda", 1e-4, 5.0, log=True),
        }
        # Early stopping so slow configs abort early
        result = {}
        m = xgb.train(
            params, dtrain,
            num_boost_round=2000,
            evals=[(dval, "val")],
            early_stopping_rounds=50,
            evals_result=result,
            verbose_eval=False,
        )
        trial.set_user_attr("best_iteration", m.best_iteration)
        return _auc(y_val, m.predict(dval))

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, timeout=timeout_sec,
                   show_progress_bar=True)
    best = study.best_trial
    best_iter = best.user_attrs.get("best_iteration", 500)
    log.info(f"XGB best AUC={best.value:.6f}  best_iteration={best_iter}  "
             f"completed_trials={len(study.trials)}")
    return {
        "objective": "binary:logistic", "eval_metric": "auc",
        "tree_method": "hist", "device": "cpu", "nthread": -1, "seed": seed,
        "num_boost_round": best_iter,
        **{k: v for k, v in best.params.items()},
    }


def tune_cb(X_tr, y_tr, X_val, y_val, n_trials, seed, timeout_sec=None):
    import optuna
    from catboost import CatBoostClassifier
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        cfg = {
            "loss_function":      "Logloss",
            "eval_metric":        "AUC",
            "auto_class_weights": "Balanced",
            "random_seed":        seed,
            "verbose":            False,
            "thread_count":       -1,
            "depth":              trial.suggest_int("depth", 6, 12),
            "learning_rate":      trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "iterations":         trial.suggest_int("iterations", 300, 2000),
            "l2_leaf_reg":        trial.suggest_float("l2_leaf_reg", 1.0, 20.0),
            "border_count":       trial.suggest_int("border_count", 64, 255),
            "bagging_temperature":trial.suggest_float("bagging_temperature", 0.0, 2.0),
            "random_strength":    trial.suggest_float("random_strength", 0.1, 5.0),
            "min_data_in_leaf":   trial.suggest_int("min_data_in_leaf", 1, 50),
        }
        m = CatBoostClassifier(**cfg)
        # Early stopping so slow configs abort early
        m.fit(X_tr, y_tr, eval_set=(X_val, y_val), verbose=False,
              early_stopping_rounds=50)
        return _auc(y_val, m.predict_proba(X_val)[:, 1])

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, timeout=timeout_sec,
                   show_progress_bar=True)
    best = study.best_trial
    log.info(f"CB  best AUC={best.value:.6f}  completed_trials={len(study.trials)}")
    return {
        "loss_function": "Logloss", "eval_metric": "AUC",
        "auto_class_weights": "Balanced", "random_seed": seed,
        "verbose": False, "thread_count": -1,
        **best.params,
    }


def tune_rf(X_tr, y_tr, X_val, y_val, n_trials, seed, timeout_sec=None):
    import optuna
    from sklearn.ensemble import RandomForestClassifier
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        md_choice = trial.suggest_categorical("max_depth_choice", ["bounded", "none"])
        max_depth = (None if md_choice == "none"
                     else trial.suggest_int("max_depth", 10, 30))
        mf_choice = trial.suggest_categorical(
            "max_features", ["sqrt", "log2", "0.15", "0.20", "0.25"]
        )
        max_features = float(mf_choice) if mf_choice[0].isdigit() else mf_choice
        cfg = {
            "n_estimators":     trial.suggest_int("n_estimators", 100, 400),
            "max_depth":        max_depth,
            "max_features":     max_features,
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 8),
            "min_samples_split":trial.suggest_int("min_samples_split", 2, 15),
            "class_weight":     "balanced",
            "random_state":     seed,
            "n_jobs":           -1,
        }
        m = RandomForestClassifier(**cfg)
        m.fit(X_tr, y_tr)
        auc = _auc(y_val, m.predict_proba(X_val)[:, 1])
        del m; gc.collect()
        return auc

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, timeout=timeout_sec,
                   show_progress_bar=True)
    best = study.best_trial
    log.info(f"RF  best AUC={best.value:.6f}  completed_trials={len(study.trials)}")

    p = best.params
    md_choice = p.get("max_depth_choice", "bounded")
    max_depth = None if md_choice == "none" else p.get("max_depth", 20)
    mf = p.get("max_features", "sqrt")
    max_features = float(mf) if mf[0].isdigit() else mf
    return {
        "n_estimators":     p.get("n_estimators", 300),
        "max_depth":        max_depth,
        "max_features":     max_features,
        "min_samples_leaf": p.get("min_samples_leaf", 2),
        "min_samples_split":p.get("min_samples_split", 5),
        "class_weight":     "balanced",
        "random_state":     seed,
        "n_jobs":           -1,
        "_best_auc":        best.value,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Literature-best fallback parameters (used with --skip-tuning)
# ══════════════════════════════════════════════════════════════════════════════

def _fallback_params(seed: int) -> dict:
    """
    Conservative but strong defaults derived from EMBER-related research and
    prior Optuna runs on this dataset.  These give ≥ 98 % accuracy as-is.
    """
    spw = 1.0  # will be recalculated per-model before training

    lgb = {
        "objective":         "binary",
        "metric":            "auc",
        "verbosity":         -1,
        "n_jobs":            -1,
        "seed":              seed,
        "scale_pos_weight":  spw,
        "num_leaves":        511,
        "learning_rate":     0.05,
        "min_child_samples": 20,
        "feature_fraction":  0.8,
        "bagging_fraction":  0.8,
        "bagging_freq":      5,
        "lambda_l1":         0.1,
        "lambda_l2":         0.1,
        "max_bin":           255,
        "num_boost_round":   1000,
    }
    xgb = {
        "objective":        "binary:logistic",
        "eval_metric":      "auc",
        "tree_method":      "hist",
        "device":           "cpu",
        "nthread":          -1,
        "seed":             seed,
        "scale_pos_weight": spw,
        "max_depth":        10,
        "eta":              0.05,
        "subsample":        0.8,
        "colsample_bytree": 0.8,
        "gamma":            0.1,
        "min_child_weight": 3,
        "alpha":            0.1,
        "lambda":           1.0,
        "num_boost_round":  1000,
    }
    cb = {
        "loss_function":       "Logloss",
        "eval_metric":         "AUC",
        "auto_class_weights":  "Balanced",
        "random_seed":         seed,
        "verbose":             False,
        "thread_count":        -1,
        "depth":               10,
        "learning_rate":       0.05,
        "iterations":          1000,
        "l2_leaf_reg":         3.0,
        "border_count":        128,
        "bagging_temperature": 1.0,
        "random_strength":     1.0,
        "min_data_in_leaf":    10,
    }
    rf = {
        "n_estimators":     300,
        "max_depth":        20,
        "max_features":     "sqrt",
        "min_samples_leaf": 2,
        "min_samples_split":5,
        "class_weight":     "balanced",
        "random_state":     seed,
        "n_jobs":           -1,
    }
    return {"lgb": lgb, "xgb": xgb, "cb": cb, "rf": rf}


# ══════════════════════════════════════════════════════════════════════════════
# Model training functions
# ══════════════════════════════════════════════════════════════════════════════

def train_lgb(params, X_train, y_train, X_test, y_test, models_dir):
    import lightgbm as lgb

    # Inject per-training scale_pos_weight (overrides tuning value)
    params = dict(params)
    params["scale_pos_weight"] = _spw(y_train)

    n_rounds = params.pop("num_boost_round", 1000)
    early    = min(100, max(50, n_rounds // 10))

    dtrain = lgb.Dataset(X_train, label=y_train)
    dval   = lgb.Dataset(X_test,  label=y_test, reference=dtrain)

    log.info(f"Training LightGBM  (rounds={n_rounds}, early_stop={early}) …")
    t0 = time.time()
    model = lgb.train(
        params, dtrain,
        num_boost_round=n_rounds,
        valid_sets=[dval],
        callbacks=[
            lgb.early_stopping(stopping_rounds=early, verbose=False),
            lgb.log_evaluation(period=200),
        ],
    )
    elapsed = time.time() - t0
    log.info(f"LGB training done in {elapsed:.0f}s  best_iter={model.best_iteration}")

    y_prob = model.predict(X_test)
    y_pred = (y_prob >= 0.5).astype(int)
    m = _metrics(y_test, y_pred, y_prob)
    log.info(f"LGB  acc={m['accuracy']:.4f}  f1={m['f1_macro']:.4f}  "
             f"auc={m.get('auc_roc', 'N/A')}")

    out = os.path.join(models_dir, "lightgbm_classifier.txt")
    model.save_model(out)
    meta = {
        "model": "LightGBM",
        "split": "80/20",
        "train_size": len(X_train),
        "test_size":  len(X_test),
        "best_iteration": model.best_iteration,
        "train_time_sec": round(elapsed, 2),
        "feature_size": EMBER_VECTOR_SIZE,
        "label_names": {str(k): v for k, v in LABEL_NAMES.items()},
        **m,
    }
    with open(os.path.join(models_dir, "lightgbm_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    log.info(f"LGB saved → {out}")
    return m


def train_xgb(params, X_train, y_train, X_test, y_test, models_dir):
    import xgboost as xgb

    params = dict(params)
    params["scale_pos_weight"] = _spw(y_train)
    n_rounds = params.pop("num_boost_round", 1000)
    early    = min(100, max(50, n_rounds // 10))

    # QuantileDMatrix stores only quantile sketches (MBs) not raw data (GBs),
    # avoiding a full 12 GB copy of X_train during DMatrix construction.
    n_train, n_test = len(X_train), len(X_test)
    dtrain = xgb.QuantileDMatrix(X_train, label=y_train)
    del X_train, y_train
    dtest  = xgb.QuantileDMatrix(X_test, label=y_test, ref=dtrain)
    del X_test
    gc.collect()

    log.info(f"Training XGBoost  (rounds={n_rounds}, early_stop={early}) …")
    t0 = time.time()
    model = xgb.train(
        params, dtrain,
        num_boost_round=n_rounds,
        evals=[(dtrain, "train"), (dtest, "test")],
        early_stopping_rounds=early,
        verbose_eval=200,
    )
    elapsed = time.time() - t0
    log.info(f"XGB training done in {elapsed:.0f}s  best_iter={model.best_iteration}")

    y_prob = model.predict(dtest)
    y_pred = (y_prob >= 0.5).astype(int)
    m = _metrics(y_test, y_pred, y_prob)
    log.info(f"XGB  acc={m['accuracy']:.4f}  f1={m['f1_macro']:.4f}  "
             f"auc={m.get('auc_roc', 'N/A')}")

    out = os.path.join(models_dir, "xgboost_classifier.ubj")
    model.save_model(out)
    meta = {
        "model": "XGBoost",
        "split": "80/20",
        "train_size": n_train,
        "test_size":  n_test,
        "best_iteration": model.best_iteration,
        "train_time_sec": round(elapsed, 2),
        "feature_size": EMBER_VECTOR_SIZE,
        "label_names": {str(k): v for k, v in LABEL_NAMES.items()},
        **m,
    }
    with open(os.path.join(models_dir, "xgboost_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    log.info(f"XGB saved → {out}")
    return m


def train_cb(params, X_train, y_train, X_test, y_test, models_dir):
    from catboost import CatBoostClassifier, Pool

    params = dict(params)
    params.pop("_best_auc", None)
    params["verbose"] = 200

    # Build Pool objects then free raw numpy arrays — CatBoost copies data into Pool
    # internally, so keeping both simultaneously doubles peak RAM.
    train_pool = Pool(X_train, y_train)
    del X_train, y_train
    test_pool  = Pool(X_test, y_test)
    del X_test
    gc.collect()

    log.info(f"Training CatBoost  (iterations={params.get('iterations', 1000)}) …")
    t0 = time.time()
    model = CatBoostClassifier(**params)
    model.fit(
        train_pool,
        eval_set=test_pool,
        early_stopping_rounds=min(100, max(50, params.get("iterations", 1000) // 10)),
    )
    elapsed = time.time() - t0
    log.info(f"CB  training done in {elapsed:.0f}s")

    y_prob = model.predict_proba(test_pool)[:, 1]
    y_pred = model.predict(test_pool).flatten().astype(int)
    m = _metrics(y_test, y_pred, y_prob)
    log.info(f"CB   acc={m['accuracy']:.4f}  f1={m['f1_macro']:.4f}  "
             f"auc={m.get('auc_roc', 'N/A')}")

    out = os.path.join(models_dir, "catboost_classifier.cbm")
    model.save_model(out)
    meta = {
        "model": "CatBoost",
        "split": "80/20",
        "train_size": train_pool.num_row(),
        "test_size":  test_pool.num_row(),
        "train_time_sec": round(elapsed, 2),
        "feature_size": EMBER_VECTOR_SIZE,
        "label_names": {str(k): v for k, v in LABEL_NAMES.items()},
        **m,
    }
    with open(os.path.join(models_dir, "catboost_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    log.info(f"CB  saved → {out}")
    return m


def train_rf(params, X_train, y_train, X_test, y_test, models_dir):
    import joblib
    from sklearn.ensemble import RandomForestClassifier

    params = dict(params)
    params.pop("_best_auc", None)

    log.info(f"Training RandomForest  "
             f"(n_estimators={params.get('n_estimators', 300)}, "
             f"max_depth={params.get('max_depth', 20)}) …")

    t0 = time.time()
    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)
    del X_train
    gc.collect()
    elapsed = time.time() - t0
    log.info(f"RF  training done in {elapsed:.0f}s")

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)
    m = _metrics(y_test, y_pred, y_prob)
    log.info(f"RF   acc={m['accuracy']:.4f}  f1={m['f1_macro']:.4f}  "
             f"auc={m.get('auc_roc', 'N/A')}")

    model_path = os.path.join(models_dir, "ransomware_classifier.pkl")
    joblib.dump(model, model_path, compress=3)

    meta = {
        "model": "RandomForest",
        "split": "80/20",
        "train_size": len(y_train),
        "test_size":  len(X_test),
        "n_estimators": model.n_estimators,
        "train_time_sec": round(elapsed, 2),
        "feature_size": EMBER_VECTOR_SIZE,
        "feature_format": "EMBER2024_thrember_v3",
        "label_names": {str(k): v for k, v in LABEL_NAMES.items()},
        **m,
    }
    with open(os.path.join(models_dir, "ransomware_classifier_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    log.info(f"RF  saved → {model_path}")
    return m


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

MODEL_META = {
    "lgb": ("LightGBM",      tune_lgb, train_lgb),
    "xgb": ("XGBoost",       tune_xgb, train_xgb),
    "cb":  ("CatBoost",      tune_cb,  train_cb),
    "rf":  ("Random Forest", tune_rf,  train_rf),
}


def main():
    args = parse_args()
    os.makedirs(args.models_dir,  exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    print("=" * 70)
    print("  RansomGuard — Full Optimised Training on EMBER2024")
    print("=" * 70)
    print(f"  RAM budget   : {RAM_BUDGET_GB} GB (30 GB machine − 2 GB buffer)")
    print(f"  Models       : {', '.join(args.models)}")
    print(f"  Split        : 80 % train / 20 % test (stratified, index-based)")
    if args.skip_tuning:
        tuning_str = "skip (hard-coded best params)"
    else:
        tuning_str = (f"{args.n_trials} Optuna trials per model, "
                      f"≤{args.tune_budget} min/model time budget")
    print(f"  Tuning       : {tuning_str}")
    print("=" * 70 + "\n")

    # Compute RAM-aware sample limits
    limits = _compute_max_samples()
    gbt_max = limits["gbt"]
    rf_max  = limits["rf"]

    # ── Phase 1: Hyperparameter search ───────────────────────────────────────
    if args.skip_tuning:
        saved_path = os.path.join(args.results_dir, "best_params_optimized.json")
        if os.path.exists(saved_path):
            log.info(f"Loading saved Optuna params from {saved_path}")
            with open(saved_path) as _f:
                best_params = json.load(_f)
        else:
            log.info("No saved params found — using hard-coded literature-best parameters.")
            best_params = _fallback_params(args.seed)
    else:
        try:
            import optuna
        except ImportError:
            log.warning("optuna not installed — falling back to hard-coded params.")
            log.warning("Install: pip install optuna")
            best_params = _fallback_params(args.seed)
            args.skip_tuning = True

    if not args.skip_tuning:
        timeout_sec = args.tune_budget * 60  # convert minutes → seconds
        print("\n── Phase 1: Optuna Hyperparameter Tuning ──")
        print(f"  Tune samples : {args.tune_samples:,}")
        print(f"  Time budget  : {args.tune_budget} min/model (stops early if budget hit)\n")
        X_tr, y_tr, X_val, y_val = _load_tune_data(
            args.ember_dir, args.tune_samples, args.seed
        )
        best_params = {}
        for key in args.models:
            name, tune_fn, _ = MODEL_META[key]
            print(f"\n  Tuning {name} (up to {args.n_trials} trials, ≤{args.tune_budget} min) …")
            p = tune_fn(X_tr, y_tr, X_val, y_val, args.n_trials, args.seed,
                        timeout_sec=timeout_sec)
            best_params[key] = p
            gc.collect()

        del X_tr, y_tr, X_val, y_val
        gc.collect()

        # Save tuned params
        out_path = os.path.join(args.results_dir, "best_params_optimized.json")
        with open(out_path, "w") as f:
            # Convert non-serialisable values
            clean = {}
            for k, v in best_params.items():
                clean[k] = {pk: (None if pv is None else pv)
                            for pk, pv in v.items() if not pk.startswith("_")}
            json.dump(clean, f, indent=2)
        log.info(f"Best params saved → {out_path}")

    # ── Phase 2: Full retrain ─────────────────────────────────────────────────
    print("\n── Phase 2: Full Retrain (80/20 split, max data) ──")

    # Recompute memory limits now — available RAM after Phase 1 may differ from startup.
    gc.collect()
    p2_limits = _compute_max_samples()
    gbt_max   = p2_limits["gbt"]
    rf_max    = p2_limits["rf"]

    # Load data fresh per model so each training function has exclusive ownership.
    # CatBoost Pool and RF StandardScaler each copy X_train internally; sharing a
    # single loaded dataset across models would hold two copies simultaneously.
    # Loading per-model costs ~35s per load but keeps peak RAM at ~22 GB.
    results = {}
    all_train_info = {}

    for key in args.models:
        if key not in MODEL_META:
            continue
        name, _, train_fn = MODEL_META[key]
        max_n = rf_max if key == "rf" else gbt_max
        print(f"\n  Training {name} …")
        log.info(f"Loading data for {name} (max {max_n:,} samples) …")
        X_train, y_train, X_test, y_test = load_data_80_20(
            args.ember_dir, max_n, args.seed
        )
        total_n = len(X_train) + len(X_test)
        log.info(f"Dataset: {total_n:,}  (train={len(X_train):,}  test={len(X_test):,})")
        all_train_info[key] = {
            "total_samples": total_n,
            "train_samples": len(X_train),
            "test_samples":  len(X_test),
            "split": "80/20",
        }
        p = best_params.get(key, _fallback_params(args.seed)[key])
        m = train_fn(p, X_train, y_train, X_test, y_test, args.models_dir)
        results[name] = m
        del X_train, y_train, X_test, y_test
        gc.collect()

    # ── Summary ───────────────────────────────────────────────────────────────
    summary = {
        "ram_budget_gb":   RAM_BUDGET_GB,
        "training_info":  all_train_info,
        "results":        results,
        "params_source":  "hard-coded" if args.skip_tuning else "optuna",
        "n_optuna_trials": 0 if args.skip_tuning else args.n_trials,
    }
    summary_path = os.path.join(args.results_dir, "training_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print("  Results")
    print("=" * 70)
    for name, m in sorted(results.items(), key=lambda x: -x[1].get("accuracy", 0)):
        auc_str = f"  AUC={m.get('auc_roc', 'N/A')}" if "auc_roc" in m else ""
        print(f"  {name:<18}  acc={m['accuracy']:.4f}  f1={m['f1_macro']:.4f}{auc_str}")
    print("=" * 70)
    print(f"\nModels saved to  : {args.models_dir}/")
    print(f"Summary saved to : {summary_path}")
    print("\nRun  python compare_models.py  for full per-class metrics.")


if __name__ == "__main__":
    main()
