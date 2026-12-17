#!/usr/bin/env python3
"""
compare_models.py
=================
Load all 4 trained classifiers, run predictions on the EMBER2024 test set
(X_test.dat / y_test.dat), and save a comparison CSV with accuracy, per-class
accuracy, prediction timing, and memory usage — all rounded to 6 decimal places.

Usage
-----
  python compare_models.py
  python compare_models.py --ember-dir data/ember2024 --out results/comparison.csv
  python compare_models.py --max-test-samples 100000   # quick smoke-test
"""

import os, sys, time, csv, gc, tracemalloc, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modules.ml_classifier import EMBER_VECTOR_SIZE, LABEL_BENIGN, LABEL_MALWARE

MODELS_DIR  = "models"
RESULTS_DIR = "results"
ROUND_DP    = 6


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Compare all 4 classifiers on EMBER2024 test set"
    )
    p.add_argument("--ember-dir",        default="data/ember2024")
    p.add_argument("--out",              default=os.path.join(RESULTS_DIR, "model_comparison.csv"))
    p.add_argument("--max-test-samples", type=int, default=None,
                   help="Cap test samples for a quick run (default: all ~720k)")
    return p.parse_args()


# ── Data loading ──────────────────────────────────────────────────────────────

def load_test_data(ember_dir: str, max_samples: int = None):
    """
    Load X_test.dat + y_test.dat via memmap — zero cost until indexed.
    Only the selected rows are pulled into RAM.
    """
    x_path = os.path.join(ember_dir, "X_test.dat")
    y_path = os.path.join(ember_dir, "y_test.dat")

    X_mm = np.memmap(x_path, dtype=np.float32, mode="r").reshape(-1, EMBER_VECTOR_SIZE)
    y_mm = np.memmap(y_path, dtype=np.int32,   mode="r")
    n    = X_mm.shape[0]

    valid_idx = np.where(y_mm[:n] != -1)[0]

    if max_samples and len(valid_idx) > max_samples:
        rng       = np.random.default_rng(42)
        valid_idx = rng.choice(valid_idx, size=max_samples, replace=False)
        valid_idx.sort()

    print(f"  Loading {len(valid_idx):,} test samples into RAM …")
    X = np.array(X_mm[valid_idx])
    y = np.where(np.array(y_mm[valid_idx]) == 1, LABEL_MALWARE, LABEL_BENIGN).astype(np.int32)
    return X, y


# ── Model loaders ─────────────────────────────────────────────────────────────

def _file_size_mb(*paths):
    return round(sum(os.path.getsize(p) for p in paths if os.path.exists(p)) / 1024**2, ROUND_DP)


def load_random_forest():
    import joblib
    mp = os.path.join(MODELS_DIR, "ransomware_classifier.pkl")
    sp = os.path.join(MODELS_DIR, "feature_scaler.pkl")
    if not os.path.exists(mp):
        return None, None
    model  = joblib.load(mp)
    scaler = joblib.load(sp) if os.path.exists(sp) else None

    def predict(X):
        return model.predict(scaler.transform(X) if scaler else X)

    return predict, _file_size_mb(mp, sp)


def load_lightgbm():
    try:
        import lightgbm as lgb
    except ImportError:
        return None, None
    path = os.path.join(MODELS_DIR, "lightgbm_classifier.txt")
    if not os.path.exists(path):
        return None, None
    model = lgb.Booster(model_file=path)

    def predict(X):
        return (model.predict(X) >= 0.5).astype(int)

    return predict, _file_size_mb(path)


def load_xgboost():
    try:
        import xgboost as xgb
    except ImportError:
        return None, None
    path = os.path.join(MODELS_DIR, "xgboost_classifier.ubj")
    if not os.path.exists(path):
        return None, None
    model = xgb.Booster()
    model.load_model(path)

    def predict(X):
        return (model.predict(xgb.DMatrix(X)) >= 0.5).astype(int)

    return predict, _file_size_mb(path)


def load_catboost():
    try:
        from catboost import CatBoostClassifier
    except ImportError:
        return None, None
    path = os.path.join(MODELS_DIR, "catboost_classifier.cbm")
    if not os.path.exists(path):
        return None, None
    model = CatBoostClassifier()
    model.load_model(path)

    def predict(X):
        return model.predict(X).flatten().astype(int)

    return predict, _file_size_mb(path)


# ── Measurement ───────────────────────────────────────────────────────────────

def evaluate(name: str, predict_fn, X: np.ndarray, y_true: np.ndarray,
             model_size_mb: float) -> dict:
    """Time predictions, measure peak memory, compute per-class accuracies."""
    gc.collect()
    tracemalloc.start()

    t0     = time.perf_counter()
    y_pred = np.asarray(predict_fn(X)).astype(np.int32)
    elapsed = time.perf_counter() - t0

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    n            = len(y_true)
    accuracy     = round(float((y_pred == y_true).sum()) / n,              ROUND_DP)

    ben_mask     = y_true == LABEL_BENIGN
    mal_mask     = y_true == LABEL_MALWARE
    benign_acc   = round(float((y_pred[ben_mask] == LABEL_BENIGN).sum())  / ben_mask.sum(),  ROUND_DP)
    malware_acc  = round(float((y_pred[mal_mask] == LABEL_MALWARE).sum()) / mal_mask.sum(), ROUND_DP)

    total_time   = round(elapsed,                   ROUND_DP)
    ms_per_sample= round(elapsed * 1000 / n,        ROUND_DP)
    samples_sec  = round(n / elapsed,               ROUND_DP)
    peak_mb      = round(peak_bytes / 1024**2,      ROUND_DP)

    return {
        "model":             name,
        "n_test_samples":    n,
        "accuracy":          accuracy,
        "benign_accuracy":   benign_acc,
        "malware_accuracy":  malware_acc,
        "total_pred_time_s": total_time,
        "ms_per_sample":     ms_per_sample,
        "samples_per_sec":   samples_sec,
        "peak_memory_mb":    peak_mb,
        "model_size_mb":     model_size_mb,
    }


# ── Main ──────────────────────────────────────────────────────────────────────

REGISTRY = [
    ("Random Forest", load_random_forest),
    ("LightGBM",      load_lightgbm),
    ("XGBoost",       load_xgboost),
    ("CatBoost",      load_catboost),
]

FIELDNAMES = [
    "model", "n_test_samples", "accuracy", "benign_accuracy", "malware_accuracy",
    "total_pred_time_s", "ms_per_sample", "samples_per_sec",
    "peak_memory_mb", "model_size_mb",
]


def main():
    args = parse_args()
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 65)
    print("  Model Comparison — EMBER2024 Test Set")
    print("=" * 65)

    print("\nLoading test data …")
    X_test, y_test = load_test_data(args.ember_dir, args.max_test_samples)
    n_ben = int((y_test == LABEL_BENIGN).sum())
    n_mal = int((y_test == LABEL_MALWARE).sum())
    print(f"  {len(X_test):,} samples — benign: {n_ben:,}  malware: {n_mal:,}\n")

    rows = []
    for name, loader in REGISTRY:
        print(f"── {name} ──")
        predict_fn, size_mb = loader()
        if predict_fn is None:
            print("  Model file not found — skipping.\n")
            continue
        print(f"  Model size : {size_mb} MB")
        print(f"  Predicting on {len(X_test):,} samples …")
        row = evaluate(name, predict_fn, X_test, y_test, size_mb)
        rows.append(row)
        print(f"  Accuracy        : {row['accuracy']:.6f}")
        print(f"  Benign accuracy : {row['benign_accuracy']:.6f}")
        print(f"  Malware accuracy: {row['malware_accuracy']:.6f}")
        print(f"  Pred time       : {row['total_pred_time_s']} s  "
              f"({row['ms_per_sample']} ms/sample)")
        print(f"  Throughput      : {row['samples_per_sec']:,.0f} samples/sec")
        print(f"  Peak memory     : {row['peak_memory_mb']} MB")
        print()
        gc.collect()

    if not rows:
        print("No models found — nothing to compare.")
        return

    # Write CSV
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Results saved → {args.out}")

    # Summary table
    print("\n" + "=" * 90)
    print(f"  {'Model':<16} {'Accuracy':>12} {'Benign':>12} {'Malware':>12} "
          f"{'Time(s)':>10} {'Speed(s/s)':>12}")
    print("=" * 90)
    for r in sorted(rows, key=lambda x: -x["accuracy"]):
        print(f"  {r['model']:<16} {r['accuracy']:>12.6f} {r['benign_accuracy']:>12.6f} "
              f"{r['malware_accuracy']:>12.6f} {r['total_pred_time_s']:>10.3f} "
              f"{r['samples_per_sec']:>12,.0f}")
    print("=" * 90)


if __name__ == "__main__":
    main()
