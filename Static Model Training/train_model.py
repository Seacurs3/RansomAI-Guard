#!/usr/bin/env python3
"""
Train RansomGuard Malware Detection Model
==========================================
Trains a Random Forest classifier on 2568-dimensional EMBER2024 feature
vectors (thrember / feature version 3).

The same vector format is produced at prediction time by static_analyzer.py,
so there is zero feature mismatch between training and production.

Quick-start
-----------
  # With EMBER2024 data directory (requires: thrember package + downloaded dataset):
  python train_model.py --ember-dir /path/to/ember2024

  # With pre-exported CSV (run export_ember_to_csv.py first):
  python train_model.py --label-csv data/ember2024_features.csv

  # Demo / offline mode (synthetic data — limited accuracy):
  python train_model.py --demo

Dataset download (one-time):
  pip install git+https://github.com/FutureComputing4AI/EMBER2024.git
  python3 -c "
    import thrember
    thrember.download_dataset('data/ember2024/', file_type='PE', split='train')
    thrember.create_vectorized_features('data/ember2024/')
  "

The trained model files are saved to:
  models/ransomware_classifier.pkl
  models/feature_scaler.pkl
  models/ransomware_classifier_meta.json
"""

import sys
import os
import argparse
import logging
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from modules.ml_classifier import (
    RansomwareClassifier,
    load_ember_dataset,
    LABEL_NAMES,
    LABEL_BENIGN,
    LABEL_MALWARE,
    EMBER_VECTOR_SIZE,
)

# Maximum samples loaded into RAM from the EMBER2024 .dat files.
# Machine has 30 GB RAM; 28 GB budget (2 GB OS buffer).
# RF model overhead ~5 GB; net data budget = 23 GB.
# 23 GB / 10272 B/sample ≈ 2,238,000 → use 1,500,000 to be safe given
# that sklearn RF stores all trees in RAM (300 trees × depth=20 ≈ 3-6 GB).
DEFAULT_MAX_SAMPLES = 1_500_000
from sklearn.model_selection import train_test_split

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="Train RansomGuard malware detection model (EMBER2024)"
    )
    src = p.add_mutually_exclusive_group()
    src.add_argument(
        "--ember-dir", default=None,
        help="Path to EMBER2024 dataset directory containing downloaded Parquet "
             "files and/or vectorized .dat files. "
             "Requires: pip install git+https://github.com/FutureComputing4AI/EMBER2024.git",
    )
    src.add_argument(
        "--label-csv", default=None,
        help="Path to pre-exported EMBER2024 CSV "
             "(generate with export_ember_to_csv.py)",
    )
    src.add_argument(
        "--demo", action="store_true",
        help="Use synthetic demo data — no download required, limited accuracy",
    )
    p.add_argument("--model-out",    default="models/ransomware_classifier.pkl")
    p.add_argument("--scaler-out",   default="models/feature_scaler.pkl")
    p.add_argument("--test-size",    type=float, default=0.2)
    p.add_argument(
        "--max-samples", type=int, default=DEFAULT_MAX_SAMPLES,
        help=(
            f"Maximum samples loaded from EMBER2024 .dat files "
            f"(default: {DEFAULT_MAX_SAMPLES:,}). "
            "Reduce if you hit OOM; increase for higher accuracy on large-RAM machines."
        ),
    )
    return p.parse_args()


def print_banner():
    print("=" * 65)
    print("  RansomGuard — Model Training (EMBER2024 thrember 2568-dim)")
    print("=" * 65)
    print()


def print_distribution(y, label="Dataset"):
    print(f"  {label}:")
    for lbl, name in LABEL_NAMES.items():
        count = int((y == lbl).sum())
        pct   = 100 * count / max(len(y), 1)
        print(f"    {name:<12}: {count:>8,}  ({pct:.1f}%)")
    print()


def create_demo_dataset() -> tuple:
    """
    Synthetic 2568-dim demo dataset matching EMBER2024 thrember vector layout.
    Binary labels: 0=benign, 1=malware.

    EMBER2024 feature version 3 layout (2568 dims):
      [0:4]      Core header / entropy summary  (4)
      [4:260]    ByteHistogram                  (256)
      [260:516]  ByteEntropyHistogram           (256)
      [516:524]  StringExtractor                (8)
      [524:534]  GeneralFileInfo                (10)
      [534:537]  COFF header                    (3)
      [537:551]  Optional header                (14)
      [551:558]  SectionInfo                    (7)
      [558:814]  ImportsInfo                    (256)
      [814:942]  ExportsInfo                    (128)
      [942:972]  DataDirectories                (30)
      [972:1227] SectionDetails                 (255)
      [1227:1295] DOSHeader                     (68)
      [1295:1383] RichHeader                    (88)
      [1383:1471] Authenticode                  (88)
      [1471:1559] PE parse warnings             (88)
      [1559:2568] (remaining / padding)         (1009)

    Accuracy will be limited — use EMBER2024 for production.
    """
    logger.warning(
        "Using synthetic demo data. "
        "For production accuracy use --ember-dir or --label-csv."
    )
    rng = np.random.default_rng(42)
    n   = 500
    X   = np.zeros((n, EMBER_VECTOR_SIZE), dtype=np.float32)
    y   = np.zeros(n, dtype=np.int32)

    BYTE_HIST_START = 4    # [4:260]
    BYTE_ENT_START  = 260  # [260:516]
    STR_START       = 516  # [516:524]
    GEN_START       = 524  # [524:534]
    IMP_START       = 558  # [558:814]
    AUTH_START      = 1383 # [1383:1471] Authenticode (new in v3)

    # ── Malware (0:250) ───────────────────────────────────────────────────────
    X[:250, BYTE_ENT_START:BYTE_ENT_START+256] = rng.uniform(0.02, 0.15, (250, 256))
    X[:250, GEN_START]       = rng.uniform(100_000, 2_000_000, 250)
    X[:250, GEN_START+1]     = rng.uniform(110_000, 2_100_000, 250)
    X[:250, IMP_START:IMP_START+146] = rng.uniform(0.005, 0.05, (250, 146))
    X[:250, STR_START]       = rng.uniform(30, 300, 250)
    X[:250, STR_START+3]     = rng.uniform(5.5, 7.9, 250)
    X[:250, AUTH_START]      = rng.uniform(0.0, 0.1, 250)
    y[:250]                  = LABEL_MALWARE

    # ── Benign (250:500) ──────────────────────────────────────────────────────
    X[250:, BYTE_HIST_START:BYTE_HIST_START+256] = rng.uniform(0.003, 0.008, (250, 256))
    X[250:, BYTE_ENT_START:BYTE_ENT_START+256]   = rng.uniform(0.001, 0.004, (250, 256))
    X[250:, GEN_START]       = rng.uniform(500_000, 5_000_000, 250)
    X[250:, IMP_START:IMP_START+256] = rng.uniform(0.0, 0.01, (250, 256))
    X[250:, STR_START]       = rng.uniform(100, 500, 250)
    X[250:, STR_START+3]     = rng.uniform(3.5, 5.5, 250)
    X[250:, AUTH_START]      = rng.uniform(0.5, 1.0, 250)
    y[250:]                  = LABEL_BENIGN

    return X, y


# ══════════════════════════════════════════════════════════════════════════════

def main():
    print_banner()
    args = parse_args()

    os.makedirs(os.path.dirname(args.model_out)  or "models", exist_ok=True)
    os.makedirs(os.path.dirname(args.scaler_out) or "models", exist_ok=True)

    # ── 1. Load dataset ───────────────────────────────────────────────────────
    if args.demo:
        print("⚠  Demo mode — synthetic 2568-dim vectors (EMBER2024 layout)")
        print("   For real accuracy: use --ember-dir or --label-csv\n")
        X, y = create_demo_dataset()
        data_source = "synthetic"

    elif args.ember_dir or args.label_csv:
        ember_path = args.ember_dir or os.path.dirname(
            os.path.abspath(args.label_csv)
        )
        print(f"Loading EMBER2024 dataset …")
        print(f"  {'Dir' if args.ember_dir else 'CSV'}: "
              f"{args.ember_dir or args.label_csv}")
        print(f"  Max samples: {args.max_samples:,}\n")
        try:
            X, y = load_ember_dataset(
                ember_path, label_csv=args.label_csv,
                max_samples=args.max_samples,
            )
            data_source = "EMBER2024"
        except FileNotFoundError as exc:
            print(f"\n✗ {exc}\n")
            print("Tip: run with --demo to verify your setup first.")
            sys.exit(1)

    else:
        # Auto-detect
        default_csv = os.path.join("data", "ember2024_features.csv")
        if os.path.exists(default_csv):
            print(f"Auto-detected: {default_csv}\n")
            X, y = load_ember_dataset(
                "data", label_csv=default_csv,
                max_samples=args.max_samples,
            )
            data_source = "EMBER2024 (auto)"
        elif os.path.isdir("data/ember2024"):
            print("Auto-detected: data/ember2024\n")
            X, y = load_ember_dataset(
                "data/ember2024",
                max_samples=args.max_samples,
            )
            data_source = "EMBER2024 (auto)"
        else:
            print("No data source specified — using synthetic demo data.\n")
            X, y = create_demo_dataset()
            data_source = "synthetic"

    print(f"✓ {len(X):,} samples loaded | {X.shape[1]} features each")
    print(f"  Feature format: EMBER2024 thrember {X.shape[1]}-dim vector")
    print_distribution(y)

    # ── 2. Train / test split ─────────────────────────────────────────────────
    print(f"Splitting {int((1-args.test_size)*100)}% train / "
          f"{int(args.test_size*100)}% test (stratified) …")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42, stratify=y
    )
    print(f"  Train: {len(X_train):,}   Test: {len(X_test):,}\n")

    # ── 3. Train ──────────────────────────────────────────────────────────────
    print("Training RandomForest classifier …")
    print("-" * 65)
    clf = RansomwareClassifier(
        model_path=args.model_out,
        scaler_path=args.scaler_out,
    )
    success = clf.train(X_train, y_train, X_test, y_test)
    print("-" * 65)

    if not success:
        print("\n✗ Training failed — check logs above.")
        sys.exit(1)

    # ── 4. Save ───────────────────────────────────────────────────────────────
    print("\nSaving model …")
    if not clf.save_model():
        print("✗ Save failed.")
        sys.exit(1)

    # ── 5. Done ───────────────────────────────────────────────────────────────
    meta_path = args.model_out.replace(".pkl", "_meta.json")
    print()
    print("=" * 65)
    print("  ✓ Training complete!")
    print("=" * 65)
    print()
    print(f"  Data source    : {data_source}")
    print(f"  Feature format : EMBER2024 thrember {X.shape[1]}-dim")
    print()
    print("  Files written:")
    print(f"    {args.model_out}")
    print(f"    {args.scaler_out}")
    print(f"    {meta_path}")
    print()
    print("  Classes:")
    for lbl, name in LABEL_NAMES.items():
        print(f"    {lbl} → {name}")
    print()
    if data_source == "synthetic":
        print("  ⚠  Model trained on synthetic data.")
        print("     Re-train with EMBER2024 for production accuracy.")
        print()
    print("  Run the application:")
    print("    python app.py")
    print()


if __name__ == "__main__":
    main()
