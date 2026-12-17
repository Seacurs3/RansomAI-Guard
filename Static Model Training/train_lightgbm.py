#!/usr/bin/env python3
"""
train_lightgbm.py
=================
Train and evaluate a LightGBM binary classifier on EMBER2024 features.
Uses an 80% train / 20% test stratified split.

Memory budget (28 GB = 30 GB machine − 2 GB OS buffer)
-------------------------------------------------------
  Bytes per sample = 2568 × 4 B (float32) = 10,272 B
  LGB bin overhead ≈ 0.8 × N × 2568 B (uint8)
  Default max_samples = 2,000,000
    → X_train ≈ 15.6 GB  X_test ≈ 3.9 GB  LGB bins ≈ 3.9 GB  total ≈ 25.9 GB

Usage
-----
  # With EMBER2024 data directory:
  python train_lightgbm.py --ember-dir /path/to/ember2024

  # With pre-exported CSV (run export_ember_to_csv.py first):
  python train_lightgbm.py --label-csv data/ember2024_features.csv

  # Synthetic demo data (no download required):
  python train_lightgbm.py --demo

Output
------
  models/lightgbm_classifier.txt   — trained LightGBM model
  models/lightgbm_meta.json        — accuracy and label info
"""

import sys
import os
import argparse
import json
import logging
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from modules.ml_classifier import (
    load_ember_dataset,
    LABEL_NAMES,
    LABEL_BENIGN,
    LABEL_MALWARE,
    EMBER_VECTOR_SIZE,
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

MODEL_OUT = "models/lightgbm_classifier.txt"
META_OUT  = "models/lightgbm_meta.json"


def parse_args():
    p = argparse.ArgumentParser(
        description="Train LightGBM malware classifier on EMBER2024 (80/20 split)"
    )
    src = p.add_mutually_exclusive_group()
    src.add_argument("--ember-dir", default=None,
                     help="Path to EMBER2024 dataset directory")
    src.add_argument("--label-csv", default=None,
                     help="Path to pre-exported EMBER2024 CSV")
    src.add_argument("--demo", action="store_true",
                     help="Use synthetic demo data")
    p.add_argument("--model-out",    default=MODEL_OUT)
    p.add_argument("--meta-out",     default=META_OUT)
    p.add_argument("--max-samples",  type=int, default=2_000_000,
                   help="Max samples loaded from .dat files (default: 2,000,000 for 28 GB RAM)")
    return p.parse_args()


def create_demo_dataset():
    logger.warning("Using synthetic demo data — limited accuracy.")
    rng = np.random.default_rng(42)
    n   = 500
    X   = np.zeros((n, EMBER_VECTOR_SIZE), dtype=np.float32)
    y   = np.zeros(n, dtype=np.int32)

    BYTE_ENT_START  = 260
    GEN_START       = 524
    IMP_START       = 558
    STR_START       = 516
    AUTH_START      = 1383
    BYTE_HIST_START = 4

    # Malware (0:250)
    X[:250, BYTE_ENT_START:BYTE_ENT_START+256] = rng.uniform(0.02, 0.15, (250, 256))
    X[:250, GEN_START]     = rng.uniform(100_000, 2_000_000, 250)
    X[:250, IMP_START:IMP_START+146] = rng.uniform(0.005, 0.05, (250, 146))
    X[:250, STR_START]     = rng.uniform(30, 300, 250)
    X[:250, STR_START+3]   = rng.uniform(5.5, 7.9, 250)
    X[:250, AUTH_START]    = rng.uniform(0.0, 0.1, 250)
    y[:250]                = LABEL_MALWARE

    # Benign (250:500)
    X[250:, BYTE_HIST_START:BYTE_HIST_START+256] = rng.uniform(0.003, 0.008, (250, 256))
    X[250:, BYTE_ENT_START:BYTE_ENT_START+256]   = rng.uniform(0.001, 0.004, (250, 256))
    X[250:, GEN_START]     = rng.uniform(500_000, 5_000_000, 250)
    X[250:, IMP_START:IMP_START+256] = rng.uniform(0.0, 0.01, (250, 256))
    X[250:, STR_START]     = rng.uniform(100, 500, 250)
    X[250:, STR_START+3]   = rng.uniform(3.5, 5.5, 250)
    X[250:, AUTH_START]    = rng.uniform(0.5, 1.0, 250)
    y[250:]                = LABEL_BENIGN

    return X, y


def main():
    try:
        import lightgbm as lgb
    except ImportError:
        print("LightGBM not installed. Run:  pip install lightgbm")
        sys.exit(1)

    args = parse_args()
    os.makedirs(os.path.dirname(args.model_out) or "models", exist_ok=True)

    print("=" * 60)
    print("  LightGBM Malware Classifier — EMBER2024 (80/20 split)")
    print("=" * 60)

    # Load dataset
    if args.demo:
        print("Mode: synthetic demo data\n")
        X, y = create_demo_dataset()
    elif args.ember_dir or args.label_csv:
        ember_path = args.ember_dir or os.path.dirname(
            os.path.abspath(args.label_csv)
        )
        print(f"Loading EMBER2024 from: {args.ember_dir or args.label_csv}")
        print(f"Max samples: {args.max_samples:,}\n")
        try:
            X, y = load_ember_dataset(ember_path, label_csv=args.label_csv,
                                      max_samples=args.max_samples)
        except FileNotFoundError as exc:
            print(f"\nError: {exc}")
            sys.exit(1)
    else:
        default_csv = os.path.join("data", "ember2024_features.csv")
        if os.path.exists(default_csv):
            X, y = load_ember_dataset("data", label_csv=default_csv,
                                      max_samples=args.max_samples)
        elif os.path.isdir("data/ember2024"):
            X, y = load_ember_dataset("data/ember2024",
                                      max_samples=args.max_samples)
        else:
            print("No data source found — using synthetic demo data.\n")
            X, y = create_demo_dataset()

    print(f"Samples: {len(X):,}  |  Features: {X.shape[1]}")
    for lbl, name in LABEL_NAMES.items():
        count = int((y == lbl).sum())
        print(f"  {name}: {count:,} ({100*count/len(y):.1f}%)")

    # 80/20 stratified split
    print("\nSplitting: 80% train / 20% test (stratified)")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"  Train: {len(X_train):,}   Test: {len(X_test):,}\n")

    # Build LightGBM datasets
    n_pos   = int((y_train == LABEL_MALWARE).sum())
    n_neg   = int((y_train == LABEL_BENIGN).sum())
    scale_pos_weight = n_neg / max(n_pos, 1)

    dtrain = lgb.Dataset(X_train, label=y_train)
    dval   = lgb.Dataset(X_test,  label=y_test, reference=dtrain)

    params = {
        "objective":         "binary",
        "metric":            "auc",
        "num_leaves":        511,
        "learning_rate":     0.05,
        "min_child_samples": 20,
        "feature_fraction":  0.8,
        "bagging_fraction":  0.8,
        "bagging_freq":      5,
        "lambda_l1":         0.1,
        "lambda_l2":         0.1,
        "max_bin":           255,
        "scale_pos_weight":  scale_pos_weight,
        "seed":              42,
        "verbosity":         -1,
        "n_jobs":            -1,
    }

    print("Training LightGBM …")
    callbacks = [
        lgb.early_stopping(stopping_rounds=100, verbose=False),
        lgb.log_evaluation(period=200),
    ]
    model = lgb.train(
        params,
        dtrain,
        num_boost_round=1500,
        valid_sets=[dval],
        callbacks=callbacks,
    )

    # Evaluate
    y_prob = model.predict(X_test)
    y_pred = (y_prob >= 0.5).astype(int)
    acc    = accuracy_score(y_test, y_pred)
    target_names = [LABEL_NAMES[i] for i in sorted(LABEL_NAMES)]

    print("\n" + "=" * 60)
    print(f"  Test Accuracy: {acc:.4f} ({acc*100:.2f}%)")
    print("=" * 60)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=target_names))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Save
    model.save_model(args.model_out)
    meta = {
        "model":        "LightGBM",
        "accuracy":     round(float(acc), 6),
        "train_size":   len(X_train),
        "test_size":    len(X_test),
        "split":        "80/20",
        "best_iteration": model.best_iteration,
        "feature_size": EMBER_VECTOR_SIZE,
        "label_names":  {str(k): v for k, v in LABEL_NAMES.items()},
    }
    with open(args.meta_out, "w") as fh:
        json.dump(meta, fh, indent=2)

    print(f"\nModel saved  → {args.model_out}")
    print(f"Meta saved   → {args.meta_out}")


if __name__ == "__main__":
    main()
