#!/usr/bin/env python3
"""
tune_and_retrain.py
===================
Phase 1 — Hyperparameter tuning
  Loads 400k stratified samples from X_train.dat and runs a hold-out
  validation search (80/20 split of that sample) across candidate configs
  for each of the 4 classifiers.

Phase 2 — Full-dataset retrain (80/20 on entire EMBER2024)
  Uses X_train.dat (3.12 M samples, ~81 %) as training set and
  X_test.dat (720 k samples, ~19 %) as the test set.
  Data is streamed in 500 k-sample chunks so it never all fits in RAM at once:
    - LightGBM / XGBoost / CatBoost : incremental boosting round addition
    - Random Forest                  : per-chunk forests merged into one

Trained models overwrite the existing files in models/.

Usage
-----
  python tune_and_retrain.py
  python tune_and_retrain.py --ember-dir data/ember2024 --tune-samples 400000
  python tune_and_retrain.py --skip-tuning          # retrain with known-good params
"""

import os, sys, time, json, gc, argparse, logging
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modules.ml_classifier import EMBER_VECTOR_SIZE, LABEL_BENIGN, LABEL_MALWARE

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
log = logging.getLogger(__name__)

MODELS_DIR  = "models"
EMBER_DIR   = "data/ember2024"
CHUNK_SIZE  = 500_000   # samples per training chunk (~5.1 GB)
TUNE_N      = 400_000   # samples used for hyperparameter search


# ══════════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ember-dir",     default=EMBER_DIR)
    p.add_argument("--tune-samples",  type=int, default=TUNE_N)
    p.add_argument("--chunk-size",    type=int, default=CHUNK_SIZE)
    p.add_argument("--skip-tuning",   action="store_true",
                   help="Skip search phase and retrain with hard-coded best params")
    return p.parse_args()


def _open_memmap(ember_dir, split="train"):
    """Return (X_memmap, y_memmap) for the given split without loading into RAM."""
    prefix = "X_train" if split == "train" else "X_test"
    yprefix = "y_train" if split == "train" else "y_test"
    xp = os.path.join(ember_dir, f"{prefix}.dat")
    yp = os.path.join(ember_dir, f"{yprefix}.dat")
    X_mm = np.memmap(xp, dtype=np.float32, mode="r").reshape(-1, EMBER_VECTOR_SIZE)
    y_mm = np.memmap(yp, dtype=np.int32,   mode="r")
    return X_mm, y_mm


def _load_sample(ember_dir, n, rng_seed=42, split="train"):
    """Draw n stratified samples from a memmap split."""
    X_mm, y_mm = _open_memmap(ember_dir, split)
    valid = np.where(y_mm[:X_mm.shape[0]] != -1)[0]
    rng   = np.random.default_rng(rng_seed)
    if len(valid) > n:
        idx = rng.choice(valid, size=n, replace=False)
        idx.sort()
    else:
        idx = valid
    X = np.array(X_mm[idx])
    y = np.where(np.array(y_mm[idx]) == 1, LABEL_MALWARE, LABEL_BENIGN).astype(np.int32)
    log.info(f"  Sample loaded: {len(X):,} rows  "
             f"benign={int((y==LABEL_BENIGN).sum()):,}  "
             f"malware={int((y==LABEL_MALWARE).sum()):,}")
    return X, y


def _chunk_generator(ember_dir, chunk_size, split="train"):
    """
    Yield (X_chunk, y_chunk) arrays one chunk at a time from a .dat split.
    Only the current chunk lives in RAM; previous chunks are freed.
    """
    X_mm, y_mm = _open_memmap(ember_dir, split)
    n_total     = X_mm.shape[0]
    starts      = range(0, n_total, chunk_size)
    for i, start in enumerate(starts):
        end   = min(start + chunk_size, n_total)
        idx   = np.arange(start, end)
        y_raw = np.array(y_mm[idx])
        mask  = y_raw != -1
        idx   = idx[mask]
        X_c   = np.array(X_mm[idx])
        y_c   = np.where(np.array(y_mm[idx]) == 1,
                         LABEL_MALWARE, LABEL_BENIGN).astype(np.int32)
        log.info(f"  Chunk {i+1}/{len(starts)}: rows {start:,}–{end:,} "
                 f"→ {len(X_c):,} labelled  "
                 f"(benign={int((y_c==LABEL_BENIGN).sum()):,}  "
                 f"malware={int((y_c==LABEL_MALWARE).sum()):,})")
        yield X_c, y_c
        del X_c, y_c
        gc.collect()


def accuracy(y_true, y_pred):
    return float((np.asarray(y_pred).astype(int) == y_true).sum()) / len(y_true)


# ══════════════════════════════════════════════════════════════════════════════
# ── LightGBM ──────────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

LGB_CONFIGS = [
    # (label, params_override)
    ("num_leaves=127 lr=0.05",       {"num_leaves": 127, "learning_rate": 0.05}),
    ("num_leaves=255 lr=0.05",       {"num_leaves": 255, "learning_rate": 0.05}),
    ("num_leaves=255 lr=0.03",       {"num_leaves": 255, "learning_rate": 0.03, "min_child_samples": 30}),
    ("num_leaves=127 l1=0.1 l2=0.1", {"num_leaves": 127, "learning_rate": 0.05,
                                       "lambda_l1": 0.1, "lambda_l2": 0.1}),
    ("num_leaves=511 lr=0.03",       {"num_leaves": 511, "learning_rate": 0.03, "min_child_samples": 50}),
]

LGB_BASE = {
    "objective":        "binary",
    "metric":           "binary_error",
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq":     5,
    "seed":             42,
    "verbosity":        -1,
    "n_jobs":           -1,
}


def tune_lgb(X_tr, y_tr, X_val, y_val):
    import lightgbm as lgb
    best_acc, best_label, best_params = 0, None, None
    n_pos = int((y_tr == LABEL_MALWARE).sum())
    n_neg = int((y_tr == LABEL_BENIGN).sum())
    spw   = n_neg / max(n_pos, 1)
    dtrain = lgb.Dataset(X_tr, label=y_tr)

    for label, overrides in LGB_CONFIGS:
        params = {**LGB_BASE, "scale_pos_weight": spw, **overrides}
        model  = lgb.train(params, dtrain, num_boost_round=500, callbacks=[lgb.log_evaluation(-1)])
        pred   = (model.predict(X_val) >= 0.5).astype(int)
        acc    = accuracy(y_val, pred)
        log.info(f"  LGB  {label:<35}  val_acc={acc:.6f}")
        if acc > best_acc:
            best_acc, best_label, best_params = acc, label, {**params}

    log.info(f"  Best LGB config: {best_label}  acc={best_acc:.6f}")
    return best_params


def train_lgb_chunked(ember_dir, params, chunk_size, X_test, y_test):
    import lightgbm as lgb
    model = None
    rounds_per_chunk = 200

    for X_c, y_c in _chunk_generator(ember_dir, chunk_size, split="train"):
        n_pos = int((y_c == LABEL_MALWARE).sum())
        n_neg = int((y_c == LABEL_BENIGN).sum())
        params["scale_pos_weight"] = n_neg / max(n_pos, 1)
        dtrain = lgb.Dataset(X_c, label=y_c, free_raw_data=True)
        model  = lgb.train(
            params, dtrain,
            num_boost_round=rounds_per_chunk,
            init_model=model,
            callbacks=[lgb.log_evaluation(50)],
        )
        del X_c, y_c, dtrain
        gc.collect()

    pred = (model.predict(X_test) >= 0.5).astype(int)
    acc  = accuracy(y_test, pred)
    log.info(f"  LGB full-dataset test accuracy: {acc:.6f}")
    model.save_model(os.path.join(MODELS_DIR, "lightgbm_classifier.txt"))

    meta = {
        "model": "LightGBM", "accuracy": round(acc, 6),
        "train_split": "80/20 full EMBER2024", "feature_size": EMBER_VECTOR_SIZE,
        "label_names": {"0": "Benign", "1": "Malware"},
    }
    with open(os.path.join(MODELS_DIR, "lightgbm_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    log.info("  Saved lightgbm_classifier.txt")
    return acc


# ══════════════════════════════════════════════════════════════════════════════
# ── XGBoost ───────────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

XGB_CONFIGS = [
    ("depth=8  eta=0.05",          {"max_depth": 8,  "eta": 0.05}),
    ("depth=10 eta=0.05",          {"max_depth": 10, "eta": 0.05}),
    ("depth=8  eta=0.03 gamma=0.1",{"max_depth": 8,  "eta": 0.03, "gamma": 0.1,
                                    "min_child_weight": 3}),
    ("depth=10 eta=0.03 ss=0.9",   {"max_depth": 10, "eta": 0.03,
                                    "subsample": 0.9, "colsample_bytree": 0.9}),
    ("depth=12 eta=0.05",          {"max_depth": 12, "eta": 0.05,
                                    "subsample": 0.8, "colsample_bytree": 0.8}),
]

XGB_BASE = {
    "objective":        "binary:logistic",
    "eval_metric":      "error",
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "seed":             42,
    "tree_method":      "hist",
    "device":           "cpu",
    "nthread":          -1,
}


def tune_xgb(X_tr, y_tr, X_val, y_val):
    import xgboost as xgb
    best_acc, best_label, best_params = 0, None, None
    n_pos = int((y_tr == LABEL_MALWARE).sum())
    n_neg = int((y_tr == LABEL_BENIGN).sum())
    spw   = n_neg / max(n_pos, 1)
    dtrain = xgb.DMatrix(X_tr, label=y_tr)
    dval   = xgb.DMatrix(X_val)

    for label, overrides in XGB_CONFIGS:
        params = {**XGB_BASE, "scale_pos_weight": spw, **overrides}
        model  = xgb.train(params, dtrain, num_boost_round=500, verbose_eval=False)
        pred   = (model.predict(dval) >= 0.5).astype(int)
        acc    = accuracy(y_val, pred)
        log.info(f"  XGB  {label:<35}  val_acc={acc:.6f}")
        if acc > best_acc:
            best_acc, best_label, best_params = acc, label, {**params}

    log.info(f"  Best XGB config: {best_label}  acc={best_acc:.6f}")
    return best_params


def train_xgb_chunked(ember_dir, params, chunk_size, X_test, y_test):
    import xgboost as xgb
    model = None
    rounds_per_chunk = 200
    dtest = xgb.DMatrix(X_test)

    for X_c, y_c in _chunk_generator(ember_dir, chunk_size, split="train"):
        n_pos = int((y_c == LABEL_MALWARE).sum())
        n_neg = int((y_c == LABEL_BENIGN).sum())
        params["scale_pos_weight"] = n_neg / max(n_pos, 1)
        dtrain = xgb.DMatrix(X_c, label=y_c)
        model  = xgb.train(
            params, dtrain,
            num_boost_round=rounds_per_chunk,
            xgb_model=model,
            verbose_eval=50,
        )
        del X_c, y_c, dtrain
        gc.collect()

    pred = (model.predict(dtest) >= 0.5).astype(int)
    acc  = accuracy(y_test, pred)
    log.info(f"  XGB full-dataset test accuracy: {acc:.6f}")
    model.save_model(os.path.join(MODELS_DIR, "xgboost_classifier.ubj"))

    meta = {
        "model": "XGBoost", "accuracy": round(acc, 6),
        "train_split": "80/20 full EMBER2024", "feature_size": EMBER_VECTOR_SIZE,
        "label_names": {"0": "Benign", "1": "Malware"},
    }
    with open(os.path.join(MODELS_DIR, "xgboost_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    log.info("  Saved xgboost_classifier.ubj")
    return acc


# ══════════════════════════════════════════════════════════════════════════════
# ── CatBoost ──────────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

CB_CONFIGS = [
    ("depth=8  lr=0.1  iter=500",  {"depth": 8,  "learning_rate": 0.1,  "iterations": 500}),
    ("depth=10 lr=0.1  iter=500",  {"depth": 10, "learning_rate": 0.1,  "iterations": 500}),
    ("depth=8  lr=0.05 iter=1000", {"depth": 8,  "learning_rate": 0.05, "iterations": 1000}),
    ("depth=10 lr=0.05 iter=1000", {"depth": 10, "learning_rate": 0.05, "iterations": 1000}),
    ("depth=8  lr=0.1  l2=5",      {"depth": 8,  "learning_rate": 0.1,  "iterations": 500,
                                    "l2_leaf_reg": 5}),
]

CB_BASE = {
    "loss_function":    "Logloss",
    "eval_metric":      "Accuracy",
    "auto_class_weights": "Balanced",
    "random_seed":      42,
    "verbose":          False,
    "thread_count":     -1,
}


def tune_cb(X_tr, y_tr, X_val, y_val):
    from catboost import CatBoostClassifier
    best_acc, best_label, best_cfg = 0, None, None

    for label, overrides in CB_CONFIGS:
        cfg   = {**CB_BASE, **overrides}
        model = CatBoostClassifier(**cfg)
        model.fit(X_tr, y_tr, eval_set=(X_val, y_val), verbose=False)
        pred  = model.predict(X_val).flatten().astype(int)
        acc   = accuracy(y_val, pred)
        log.info(f"  CB   {label:<35}  val_acc={acc:.6f}")
        if acc > best_acc:
            best_acc, best_label, best_cfg = acc, label, {**cfg}

    log.info(f"  Best CB  config: {best_label}  acc={best_acc:.6f}")
    return best_cfg


def train_cb_chunked(ember_dir, cfg, chunk_size, X_test, y_test):
    from catboost import CatBoostClassifier
    model       = None
    iters_chunk = cfg.get("iterations", 500)

    for i, (X_c, y_c) in enumerate(_chunk_generator(ember_dir, chunk_size, split="train")):
        chunk_cfg = {**cfg, "verbose": 50}
        cb = CatBoostClassifier(**chunk_cfg)
        if model is None:
            cb.fit(X_c, y_c)
        else:
            cb.fit(X_c, y_c, init_model=model)
        model = cb
        del X_c, y_c
        gc.collect()

    pred = model.predict(X_test).flatten().astype(int)
    acc  = accuracy(y_test, pred)
    log.info(f"  CB  full-dataset test accuracy: {acc:.6f}")
    model.save_model(os.path.join(MODELS_DIR, "catboost_classifier.cbm"))

    meta = {
        "model": "CatBoost", "accuracy": round(acc, 6),
        "train_split": "80/20 full EMBER2024", "feature_size": EMBER_VECTOR_SIZE,
        "label_names": {"0": "Benign", "1": "Malware"},
    }
    with open(os.path.join(MODELS_DIR, "catboost_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    log.info("  Saved catboost_classifier.cbm")
    return acc


# ══════════════════════════════════════════════════════════════════════════════
# ── Random Forest ─────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

RF_CONFIGS = [
    ("n=300 depth=20 feat=sqrt",  {"n_estimators": 300, "max_depth": 20, "max_features": "sqrt"}),
    ("n=300 depth=None feat=sqrt",{"n_estimators": 300, "max_depth": None,"max_features": "sqrt"}),
    ("n=300 depth=30 feat=sqrt",  {"n_estimators": 300, "max_depth": 30, "max_features": "sqrt"}),
    ("n=300 depth=20 feat=0.2",   {"n_estimators": 300, "max_depth": 20, "max_features": 0.2}),
    ("n=300 depth=20 leaf=2",     {"n_estimators": 300, "max_depth": 20, "max_features": "sqrt",
                                   "min_samples_leaf": 2}),
]

RF_BASE = {
    "class_weight": "balanced",
    "random_state": 42,
    "n_jobs":       -1,
}


def tune_rf(X_tr, y_tr, X_val, y_val):
    from sklearn.ensemble import RandomForestClassifier
    best_acc, best_label, best_cfg = 0, None, None

    for label, overrides in RF_CONFIGS:
        cfg   = {**RF_BASE, **overrides}
        model = RandomForestClassifier(**cfg)
        model.fit(X_tr, y_tr)
        pred  = model.predict(X_val)
        acc   = accuracy(y_val, pred)
        log.info(f"  RF   {label:<35}  val_acc={acc:.6f}")
        del model
        gc.collect()
        if acc > best_acc:
            best_acc, best_label, best_cfg = acc, label, {**cfg}

    log.info(f"  Best RF  config: {best_label}  acc={best_acc:.6f}")
    return best_cfg


def train_rf_chunked(ember_dir, cfg, chunk_size, X_test, y_test):
    """
    Train one sub-forest per chunk then merge all trees into a single RF.
    Each sub-forest contributes trees trained on a distinct data chunk.
    The merged forest predicts by majority vote across all trees.
    """
    from sklearn.ensemble import RandomForestClassifier
    import joblib

    n_chunks     = -(-3_120_000 // chunk_size)   # ceil division estimate
    trees_per_chunk = max(50, cfg.get("n_estimators", 300) // n_chunks)
    chunk_cfg    = {**cfg, "n_estimators": trees_per_chunk}

    all_estimators     = []
    all_classes        = None
    n_features_in      = EMBER_VECTOR_SIZE
    n_outputs          = 1

    for X_c, y_c in _chunk_generator(ember_dir, chunk_size, split="train"):
        sub_rf = RandomForestClassifier(**chunk_cfg)
        sub_rf.fit(X_c, y_c)
        all_estimators.extend(sub_rf.estimators_)
        all_classes = sub_rf.classes_
        del X_c, y_c, sub_rf
        gc.collect()

    # Merge all trees into one RF without re-fitting
    merged = RandomForestClassifier(**{**chunk_cfg, "n_estimators": len(all_estimators)})
    merged.estimators_    = all_estimators
    merged.n_estimators   = len(all_estimators)
    merged.classes_       = all_classes
    merged.n_classes_     = len(all_classes)
    merged.n_features_in_ = n_features_in
    merged.n_outputs_     = n_outputs
    # sklearn requires these internal attributes for predict()
    merged.estimators_features_ = [
        np.arange(n_features_in) for _ in all_estimators
    ]

    pred = merged.predict(X_test)
    acc  = accuracy(y_test, pred)
    log.info(f"  RF  full-dataset test accuracy: {acc:.6f}")

    # Save via joblib (scaler not needed — RF does not require scaling)
    model_path  = os.path.join(MODELS_DIR, "ransomware_classifier.pkl")
    scaler_path = os.path.join(MODELS_DIR, "feature_scaler.pkl")
    joblib.dump(merged, model_path, compress=3)

    # Rebuild scaler on a sample so app.py still loads correctly
    from sklearn.preprocessing import StandardScaler
    X_mm, y_mm = _open_memmap(ember_dir, "train")
    rng   = np.random.default_rng(42)
    idx   = rng.choice(np.where(y_mm[:X_mm.shape[0]] != -1)[0], size=50_000, replace=False)
    idx.sort()
    scaler = StandardScaler()
    scaler.fit(np.array(X_mm[idx]))
    joblib.dump(scaler, scaler_path)

    meta = {
        "label_names":    {"0": "Benign", "1": "Malware"},
        "feature_size":   EMBER_VECTOR_SIZE,
        "feature_format": "EMBER2024_thrember_v3",
        "n_estimators":   len(all_estimators),
        "accuracy":       round(acc, 6),
        "train_split":    "80/20 full EMBER2024",
    }
    with open(os.path.join(MODELS_DIR, "ransomware_classifier_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    log.info(f"  Saved ransomware_classifier.pkl ({len(all_estimators)} trees)")
    return acc


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    args = parse_args()
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("=" * 65)
    print("  Phase 1 — Hyperparameter Tuning")
    print("=" * 65)

    # ── Load tuning sample (single load, reused across all models) ────────────
    if not args.skip_tuning:
        log.info(f"Loading {args.tune_samples:,} tuning samples …")
        X_all, y_all = _load_sample(args.ember_dir, args.tune_samples)

        split = int(0.8 * len(X_all))
        X_tr, y_tr = X_all[:split], y_all[:split]
        X_val, y_val = X_all[split:], y_all[split:]
        log.info(f"  Tuning train: {len(X_tr):,}  val: {len(X_val):,}")

        log.info("Tuning LightGBM …")
        lgb_params = tune_lgb(X_tr, y_tr, X_val, y_val)

        log.info("Tuning XGBoost …")
        xgb_params = tune_xgb(X_tr, y_tr, X_val, y_val)

        log.info("Tuning CatBoost …")
        cb_cfg = tune_cb(X_tr, y_tr, X_val, y_val)

        log.info("Tuning Random Forest …")
        rf_cfg = tune_rf(X_tr, y_tr, X_val, y_val)

        del X_all, X_tr, y_tr, X_val, y_val
        gc.collect()

    else:
        log.info("Skipping tuning — using hard-coded best configs")
        lgb_params = {**LGB_BASE, "num_leaves": 255, "learning_rate": 0.05,
                      "scale_pos_weight": 1.0}
        xgb_params = {**XGB_BASE, "max_depth": 10, "eta": 0.05,
                      "scale_pos_weight": 1.0}
        cb_cfg     = {**CB_BASE, "depth": 10, "learning_rate": 0.05, "iterations": 1000}
        rf_cfg     = {**RF_BASE, "n_estimators": 300, "max_depth": None,
                      "max_features": "sqrt"}

    print("\n" + "=" * 65)
    print("  Phase 2 — Full-Dataset Retrain (80/20 on entire EMBER2024)")
    print("=" * 65)
    print(f"  Training set : X_train.dat (~3.12 M samples)")
    print(f"  Test set     : X_test.dat  (~720 k samples)")
    print(f"  Chunk size   : {args.chunk_size:,} samples per chunk\n")

    # Load the full test set once (720k × 2568 × 4B ≈ 7.4 GB — fits in RAM)
    log.info("Loading full test set (X_test.dat) into RAM …")
    X_mm, y_mm = _open_memmap(args.ember_dir, "test")
    valid = np.where(y_mm[:X_mm.shape[0]] != -1)[0]
    X_test = np.array(X_mm[valid])
    y_test = np.where(np.array(y_mm[valid]) == 1,
                      LABEL_MALWARE, LABEL_BENIGN).astype(np.int32)
    log.info(f"  Test: {len(X_test):,} samples  "
             f"benign={int((y_test==LABEL_BENIGN).sum()):,}  "
             f"malware={int((y_test==LABEL_MALWARE).sum()):,}")

    results = {}

    log.info("\n── LightGBM full retrain ──")
    results["LightGBM"] = train_lgb_chunked(
        args.ember_dir, lgb_params, args.chunk_size, X_test, y_test
    )

    log.info("\n── XGBoost full retrain ──")
    results["XGBoost"] = train_xgb_chunked(
        args.ember_dir, xgb_params, args.chunk_size, X_test, y_test
    )

    log.info("\n── CatBoost full retrain ──")
    results["CatBoost"] = train_cb_chunked(
        args.ember_dir, cb_cfg, args.chunk_size, X_test, y_test
    )

    log.info("\n── Random Forest full retrain ──")
    results["Random Forest"] = train_rf_chunked(
        args.ember_dir, rf_cfg, args.chunk_size, X_test, y_test
    )

    print("\n" + "=" * 65)
    print("  Full-Dataset Retrain Results")
    print("=" * 65)
    for name, acc in sorted(results.items(), key=lambda x: -x[1]):
        print(f"  {name:<18} test accuracy: {acc:.6f}")
    print("=" * 65)
    print("\nAll models saved to models/. Run compare_models.py for full metrics.")


if __name__ == "__main__":
    main()
