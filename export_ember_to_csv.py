#!/usr/bin/env python3
"""
export_ember_to_csv.py
----------------------
One-time utility: reads the raw EMBER 2018 dataset and writes a flat CSV
that ml_classifier.py can load without the ember Python package.

Usage
-----
  pip install ember numpy pandas
  python export_ember_to_csv.py --ember-dir /path/to/ember2018_v2 --out data/ember_features.csv

The CSV will contain:
  sha256, label_3class (0=benign, 1=malware), <2381 feature columns>

EMBER dataset download
----------------------
  Official: https://github.com/elastic/ember
  Direct:   https://ember.elastic.co/ember_dataset_2018_2.tar.bz2  (~3 GB)
"""

import argparse
import json
import logging
import os

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ember-dir", required=True, help="Path to EMBER 2018 directory")
    p.add_argument("--out", default="data/ember_features.csv",
                   help="Output CSV path (default: data/ember_features.csv)")
    p.add_argument("--limit", type=int, default=None,
                   help="Limit rows per split (useful for quick testing)")
    return p.parse_args()


def load_ember(ember_dir, limit=None):
    try:
        import ember
    except ImportError:
        raise ImportError("Run:  pip install ember")

    logger.info("Reading vectorised features …")
    X_tr, y_tr, X_te, y_te = ember.read_vectorized_features(
        ember_dir, feature_version=2
    )
    X = np.vstack([X_tr, X_te])
    y = np.concatenate([y_tr, y_te])

    # Drop unlabelled
    mask = y != -1
    X, y = X[mask], y[mask]

    if limit:
        X, y = X[:limit], y[:limit]

    # Try to read family metadata for ransomware tagging
    metadata_files = sorted([
        os.path.join(ember_dir, f)
        for f in os.listdir(ember_dir)
        if f.endswith("_metadata.jsonl")
    ])
    sha256_list = []
    family_list = []

    if metadata_files:
        logger.info(f"Reading {len(metadata_files)} metadata file(s) …")
        raw_sha   = []
        raw_family = []
        for mf in metadata_files:
            with open(mf) as fh:
                for line in fh:
                    try:
                        m = json.loads(line)
                        raw_sha.append(m.get("sha256", ""))
                        raw_family.append(m.get("label", "").lower())
                    except Exception:
                        raw_sha.append("")
                        raw_family.append("")

        # Align with filtered rows
        raw_sha    = [raw_sha[i]    for i in range(len(mask)) if mask[i]]
        raw_family = [raw_family[i] for i in range(len(mask)) if mask[i]]
        if limit:
            raw_sha    = raw_sha[:limit]
            raw_family = raw_family[:limit]
        sha256_list = raw_sha
        family_list = raw_family
    else:
        sha256_list = [""] * len(y)
        family_list = [""] * len(y)

    # Build binary labels: 0=benign, 1=malware
    label3 = [0 if lbl == 0 else 1 for lbl in y]
    _ = family_list  # kept for alignment logic above, not used for labelling

    return X, np.array(label3), sha256_list


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    X, y3, sha256s = load_ember(args.ember_dir, limit=args.limit)

    logger.info(f"Building DataFrame ({len(X)} rows × {X.shape[1]+2} cols) …")
    feature_cols = {f"f{i}": X[:, i] for i in range(X.shape[1])}
    df = pd.DataFrame(feature_cols)
    df.insert(0, "sha256", sha256s)
    df.insert(1, "label_3class", y3)

    logger.info(f"Writing {args.out} …")
    df.to_csv(args.out, index=False)

    logger.info(
        f"Done. {(y3==0).sum():,} benign | "
        f"{(y3==1).sum():,} malware"
    )
    print(f"\n✓ Exported to: {args.out}")
    print(f"  Rows     : {len(df):,}")
    print(f"  Features : {X.shape[1]}")
    print(f"\nNext step:")
    print(f"  python train_model.py --label-csv {args.out}")


if __name__ == "__main__":
    main()
