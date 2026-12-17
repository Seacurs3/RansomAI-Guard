"""
ML Classifier Module - EMBER2024 Feature Version 3 (Thrember) Compatible
=========================================================================
Trains and serves a Random Forest classifier on the 2568-dimensional
feature vector produced by static_analyzer.py and the EMBER2024 dataset.

Because training (EMBER2024 / thrember) and prediction (StaticAnalyzer.analyze_file)
both produce identical 2568-dim vectors there is zero feature mismatch.

Classes:
  0 = Benign
  1 = Malware

Usage:
  # Training (done once, model shipped with product):
  clf = RansomwareClassifier(model_path=..., scaler_path=...)
  clf.train(X_train, y_train, X_test, y_test)
  clf.save_model()

  # Prediction (at runtime in the email gateway):
  analysis = static_analyzer.analyze_file(filepath)
  result   = clf.predict_from_analysis(analysis)
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (classification_report, confusion_matrix,
                              accuracy_score)
import joblib
import logging

logger = logging.getLogger(__name__)

# ── Label constants ───────────────────────────────────────────────────────────
LABEL_BENIGN  = 0
LABEL_MALWARE = 1

LABEL_NAMES = {
    LABEL_BENIGN:  "Benign",
    LABEL_MALWARE: "Malware",
}

# EMBER2024 feature version 3 (thrember) vector size
# Expanded from 2381 (EMBER2018 v2) with DOS header, Rich header,
# Authenticode signature, and PE parse warning features.
EMBER_VECTOR_SIZE = 2568


# ══════════════════════════════════════════════════════════════════════════════

class RansomwareClassifier:
    """
    Binary malware classifier operating on 2568-dim EMBER2024 feature vectors.
    Training and prediction use identical feature spaces — no mismatch.
    """

    def __init__(self, model_path: str = None, scaler_path: str = None):
        self.model = RandomForestClassifier(
            n_estimators=300,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
            oob_score=False,
        )
        self.scaler      = StandardScaler()
        self.model_path  = model_path
        self.scaler_path = scaler_path
        self.is_trained  = False
        self.label_names = LABEL_NAMES

        logger.info("RansomwareClassifier (EMBER2024 thrember 2568-dim, binary) initialised")

    # ── Training ──────────────────────────────────────────────────────────────

    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_test: np.ndarray = None, y_test: np.ndarray = None):
        """
        Fit the classifier on EMBER2024 feature vectors.

        Parameters
        ----------
        X_train : ndarray (n_samples, 2568)
        y_train : ndarray (n_samples,)  — 0/1 labels
        X_test  : optional held-out set for evaluation
        y_test  : optional labels for X_test
        """
        try:
            logger.info(f"Training on {len(X_train):,} samples × "
                        f"{X_train.shape[1]} features")
            self._log_distribution("Train", y_train)

            # Validate feature dimensionality
            if X_train.shape[1] != EMBER_VECTOR_SIZE:
                logger.warning(
                    f"Expected {EMBER_VECTOR_SIZE} features, "
                    f"got {X_train.shape[1]} — proceeding anyway"
                )

            # Scale
            X_train_sc = self.scaler.fit_transform(X_train)

            # Fit
            self.model.fit(X_train_sc, y_train)

            # Cross-validation
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            cv  = cross_val_score(self.model, X_train_sc, y_train,
                                  cv=skf, scoring="f1_macro")
            logger.info(f"CV macro-F1: {cv.mean():.4f} (+/- {cv.std()*2:.4f})")

            # Test evaluation
            if X_test is not None and y_test is not None:
                self._evaluate(X_test, y_test)

            # Top feature importance
            self._log_feature_importance(top_n=15)

            self.is_trained = True
            logger.info("✓ Training complete")
            return True

        except Exception as exc:
            logger.error(f"Training failed: {exc}", exc_info=True)
            return False

    def _evaluate(self, X_test, y_test):
        X_sc   = self.scaler.transform(X_test)
        y_pred = self.model.predict(X_sc)
        acc    = accuracy_score(y_test, y_pred)
        logger.info(f"Test accuracy: {acc:.4f}")
        target_names = [LABEL_NAMES[i] for i in sorted(LABEL_NAMES)]
        logger.info(
            "\nClassification Report:\n"
            + classification_report(y_test, y_pred, target_names=target_names)
        )
        logger.info(f"\nConfusion Matrix:\n{confusion_matrix(y_test, y_pred)}")

    def _log_distribution(self, name: str, y):
        dist = {LABEL_NAMES[k]: int((y == k).sum()) for k in LABEL_NAMES if k in LABEL_NAMES}
        logger.info(f"{name} distribution: {dist}")

    def _log_feature_importance(self, top_n: int = 15):
        if not hasattr(self.model, "feature_importances_"):
            return
        imp = self.model.feature_importances_
        top_idx = np.argsort(imp)[::-1][:top_n]
        logger.info("Top feature importances (by EMBER2024 vector index):")
        for rank, idx in enumerate(top_idx, 1):
            logger.info(f"  {rank:>2}. index={idx:<5}  importance={imp[idx]:.5f}")

    # ── Prediction ────────────────────────────────────────────────────────────

    def predict_from_analysis(self, analysis: dict) -> dict:
        """
        Predict from a StaticAnalyzer.analyze_file() result dict.
        The 'ember_vector' key must be present.

        Returns
        -------
        dict with keys:
          label, label_name, is_malware,
          confidence, probabilities,
          malware_probability, benign_probability
        """
        vec = analysis.get("ember_vector")
        if vec is None:
            logger.error("No ember_vector in analysis result")
            return self._default_prediction()

        if not isinstance(vec, np.ndarray):
            vec = np.array(vec, dtype=np.float32)

        return self.predict(vec.reshape(1, -1))

    def predict(self, features: np.ndarray) -> dict:
        """
        Predict from a raw (1, 2568) feature array.
        """
        if not self.is_trained:
            logger.warning("Model not trained — returning default prediction")
            return self._default_prediction()

        try:
            features_sc = self.scaler.transform(features)
            label       = int(self.model.predict(features_sc)[0])
            proba       = self.model.predict_proba(features_sc)[0]

            classes     = list(self.model.classes_)
            proba_named = {
                LABEL_NAMES[int(c)]: float(proba[i])
                for i, c in enumerate(classes)
                if int(c) in LABEL_NAMES
            }

            return {
                "label":               label,
                "label_name":          LABEL_NAMES.get(label, "Unknown"),
                "is_malware":          label == LABEL_MALWARE,
                "confidence":          float(max(proba)),
                "probabilities":       proba_named,
                "malware_probability": proba_named.get("Malware", 0.0),
                "benign_probability":  proba_named.get("Benign", 0.0),
            }

        except Exception as exc:
            logger.error(f"Prediction error: {exc}", exc_info=True)
            return self._default_prediction(error=str(exc))

    @staticmethod
    def _default_prediction(error: str = None) -> dict:
        base = {
            "label":               LABEL_BENIGN,
            "label_name":          "Unknown",
            "is_malware":          False,
            "confidence":          0.0,
            "probabilities":       {},
            "malware_probability": 0.0,
            "benign_probability":  0.0,
        }
        if error:
            base["error"] = error
        return base

    # ── Persistence ───────────────────────────────────────────────────────────

    def save_model(self, model_path: str = None, scaler_path: str = None):
        try:
            model_path  = model_path  or self.model_path
            scaler_path = scaler_path or self.scaler_path

            if model_path:
                joblib.dump(self.model, model_path)
                logger.info(f"✓ Model  → {model_path}")
            if scaler_path:
                joblib.dump(self.scaler, scaler_path)
                logger.info(f"✓ Scaler → {scaler_path}")

            # Save metadata
            if model_path:
                meta = {
                    "label_names":    {str(k): v for k, v in LABEL_NAMES.items()},
                    "feature_size":   EMBER_VECTOR_SIZE,
                    "feature_format": "EMBER2024_thrember_v3",
                }
                meta_path = model_path.replace(".pkl", "_meta.json")
                with open(meta_path, "w") as fh:
                    json.dump(meta, fh, indent=2)
                logger.info(f"✓ Meta   → {meta_path}")
            return True

        except Exception as exc:
            logger.error(f"Save failed: {exc}")
            return False

    def load_model(self, model_path: str = None, scaler_path: str = None):
        try:
            model_path  = model_path  or self.model_path
            scaler_path = scaler_path or self.scaler_path

            if model_path and os.path.exists(model_path):
                self.model      = joblib.load(model_path)
                self.is_trained = True
                logger.info(f"✓ Model loaded from {model_path}")
            else:
                logger.warning(f"Model file not found: {model_path}")
                return False

            if scaler_path and os.path.exists(scaler_path):
                self.scaler = joblib.load(scaler_path)
                logger.info(f"✓ Scaler loaded from {scaler_path}")
            else:
                logger.warning("Scaler not found — fresh StandardScaler created")
                self.scaler = StandardScaler()

            return True

        except Exception as exc:
            logger.error(f"Load failed: {exc}", exc_info=True)
            self.is_trained = False
            return False


# ══════════════════════════════════════════════════════════════════════════════

class LightGBMClassifier:
    """
    Binary malware classifier using LightGBM on 2568-dim EMBER2024 vectors.

    Drop-in replacement for RansomwareClassifier: exposes the same
    `predict_from_analysis`, `predict`, `load_model`, and `is_trained`
    attributes used by EmailGatewayMain.

    Per benchmark in Static Testing Results/model_comparison.csv, LightGBM
    achieved the best overall results on EMBER2024:
        accuracy=98.95%, AUC-ROC=99.95%, ~244k samples/sec, 13.5 MB model.

    LightGBM outputs do NOT require feature scaling — tree-based splits
    are scale-invariant — so no StandardScaler is loaded.
    """

    def __init__(self, model_path: str = None):
        self.model       = None
        self.model_path  = model_path
        self.is_trained  = False
        self.label_names = LABEL_NAMES
        logger.info("LightGBMClassifier (EMBER2024 thrember 2568-dim, binary) initialised")

    # ── Prediction ────────────────────────────────────────────────────────────

    def predict_from_analysis(self, analysis: dict) -> dict:
        """Predict from a StaticAnalyzer.analyze_file() result dict."""
        vec = analysis.get("ember_vector")
        if vec is None:
            logger.error("No ember_vector in analysis result")
            return RansomwareClassifier._default_prediction()

        if not isinstance(vec, np.ndarray):
            vec = np.array(vec, dtype=np.float32)

        return self.predict(vec.reshape(1, -1))

    def predict(self, features: np.ndarray) -> dict:
        """Predict from a raw (1, 2568) feature array."""
        if not self.is_trained or self.model is None:
            logger.warning("LightGBM model not loaded — returning default prediction")
            return RansomwareClassifier._default_prediction()

        try:
            # LightGBM Booster.predict returns the positive-class probability
            # for binary objective.
            malware_prob = float(self.model.predict(features)[0])
            benign_prob  = 1.0 - malware_prob
            label        = LABEL_MALWARE if malware_prob >= 0.5 else LABEL_BENIGN

            return {
                "label":               label,
                "label_name":          LABEL_NAMES.get(label, "Unknown"),
                "is_malware":          label == LABEL_MALWARE,
                "confidence":          max(malware_prob, benign_prob),
                "probabilities":       {
                    "Benign":  benign_prob,
                    "Malware": malware_prob,
                },
                "malware_probability": malware_prob,
                "benign_probability":  benign_prob,
            }

        except Exception as exc:
            logger.error(f"LightGBM prediction error: {exc}", exc_info=True)
            return RansomwareClassifier._default_prediction(error=str(exc))

    # ── Persistence ───────────────────────────────────────────────────────────

    def load_model(self, model_path: str = None):
        try:
            import lightgbm as lgb
        except ImportError:
            logger.error("LightGBM is not installed. Run: pip install lightgbm")
            self.is_trained = False
            return False

        try:
            model_path = model_path or self.model_path
            if not model_path or not os.path.exists(model_path):
                logger.warning(f"LightGBM model file not found: {model_path}")
                self.is_trained = False
                return False

            self.model      = lgb.Booster(model_file=model_path)
            self.is_trained = True
            logger.info(f"✓ LightGBM model loaded from {model_path}")
            return True

        except Exception as exc:
            logger.error(f"LightGBM load failed: {exc}", exc_info=True)
            self.is_trained = False
            return False


# ══════════════════════════════════════════════════════════════════════════════

class CatBoostMalwareClassifier:
    """
    Binary malware classifier using CatBoost on 2568-dim EMBER2024 vectors.

    Drop-in replacement for RansomwareClassifier / LightGBMClassifier:
    exposes the same `predict_from_analysis`, `predict`, `load_model`, and
    `is_trained` attributes used by EmailGatewayMain.

    Per benchmark in Static Testing Results/model_comparison.csv:
        accuracy=98.03%, AUC-ROC≈0.999, ~304k samples/sec, 2.1 MB model.

    CatBoost is tree-based, so no feature scaling is required.
    """

    def __init__(self, model_path: str = None):
        self.model       = None
        self.model_path  = model_path
        self.is_trained  = False
        self.label_names = LABEL_NAMES
        logger.info("CatBoostMalwareClassifier (EMBER2024 thrember 2568-dim, binary) initialised")

    # ── Prediction ────────────────────────────────────────────────────────────

    def predict_from_analysis(self, analysis: dict) -> dict:
        """Predict from a StaticAnalyzer.analyze_file() result dict."""
        vec = analysis.get("ember_vector")
        if vec is None:
            logger.error("No ember_vector in analysis result")
            return RansomwareClassifier._default_prediction()

        if not isinstance(vec, np.ndarray):
            vec = np.array(vec, dtype=np.float32)

        return self.predict(vec.reshape(1, -1))

    def predict(self, features: np.ndarray) -> dict:
        """Predict from a raw (1, 2568) feature array."""
        if not self.is_trained or self.model is None:
            logger.warning("CatBoost model not loaded — returning default prediction")
            return RansomwareClassifier._default_prediction()

        try:
            proba   = self.model.predict_proba(features)[0]
            classes = list(self.model.classes_)
            proba_named = {
                LABEL_NAMES[int(c)]: float(proba[i])
                for i, c in enumerate(classes)
                if int(c) in LABEL_NAMES
            }
            malware_prob = proba_named.get("Malware", 0.0)
            benign_prob  = proba_named.get("Benign", 1.0 - malware_prob)
            label        = LABEL_MALWARE if malware_prob >= 0.5 else LABEL_BENIGN

            return {
                "label":               label,
                "label_name":          LABEL_NAMES.get(label, "Unknown"),
                "is_malware":          label == LABEL_MALWARE,
                "confidence":          float(max(malware_prob, benign_prob)),
                "probabilities":       proba_named,
                "malware_probability": float(malware_prob),
                "benign_probability":  float(benign_prob),
            }

        except Exception as exc:
            logger.error(f"CatBoost prediction error: {exc}", exc_info=True)
            return RansomwareClassifier._default_prediction(error=str(exc))

    # ── Persistence ───────────────────────────────────────────────────────────

    def load_model(self, model_path: str = None):
        try:
            from catboost import CatBoostClassifier as _CBC
        except ImportError:
            logger.error("CatBoost is not installed. Run: pip install catboost")
            self.is_trained = False
            return False

        try:
            model_path = model_path or self.model_path
            if not model_path or not os.path.exists(model_path):
                logger.warning(f"CatBoost model file not found: {model_path}")
                self.is_trained = False
                return False

            self.model = _CBC()
            self.model.load_model(model_path)
            self.is_trained = True
            logger.info(f"✓ CatBoost model loaded from {model_path}")
            return True

        except Exception as exc:
            logger.error(f"CatBoost load failed: {exc}", exc_info=True)
            self.is_trained = False
            return False


# ══════════════════════════════════════════════════════════════════════════════
# EMBER2024 DATASET LOADER
# ══════════════════════════════════════════════════════════════════════════════

def load_ember_dataset(ember_data_dir: str, label_csv: str = None,
                       max_samples: int = None):
    """
    Load EMBER2024 dataset and return (X, y) arrays in 2568-dim format.

    Tries in order:
      1. Direct memmap of .dat vector files (zero-copy, then stratified sample)
      2. thrember package API (fallback — loads everything into RAM)
      3. Pre-exported CSV

    Parameters
    ----------
    ember_data_dir : str
        Directory containing .dat / .jsonl / .csv files.
    label_csv : str, optional
        Explicit path to a pre-exported CSV.
    max_samples : int, optional
        If set, randomly draw at most this many labelled samples from the
        dataset.  Useful when the full dataset exceeds available RAM.
        Sampling is stratified (equal proportion per class).

    Returns
    -------
    X : ndarray (n_samples, 2568)
    y : ndarray (n_samples,)   — 0=benign / 1=malware
    """
    # ── Strategy 1 — direct memmap of .dat files (memory-efficient) ──────────
    # X_train.dat / X_test.dat are raw float32 arrays written by thrember.
    # Reading them as memmaps costs no RAM; only the sampled rows are loaded.
    x_train_dat = os.path.join(ember_data_dir, "X_train.dat")
    y_train_dat = os.path.join(ember_data_dir, "y_train.dat")
    x_test_dat  = os.path.join(ember_data_dir, "X_test.dat")
    y_test_dat  = os.path.join(ember_data_dir, "y_test.dat")

    if os.path.exists(x_train_dat) and os.path.exists(y_train_dat):
        try:
            logger.info("Loading via memmap of .dat files (memory-efficient) …")
            X_all, y_all = _load_from_dat_memmap(
                x_train_dat, y_train_dat,
                x_test_dat  if os.path.exists(x_test_dat)  else None,
                y_test_dat  if os.path.exists(y_test_dat)  else None,
                max_samples=max_samples,
            )
            logger.info(
                f"EMBER2024 loaded — {(y_all==LABEL_BENIGN).sum():,} benign | "
                f"{(y_all==LABEL_MALWARE).sum():,} malware"
            )
            return X_all, y_all
        except Exception as exc:
            logger.warning(f"Memmap load failed ({exc}) — trying thrember API")

    # ── Strategy 2 — thrember package API (loads full arrays into RAM) ────────
    try:
        import thrember
        logger.info("Loading via thrember package …")

        dat_files = [
            f for f in os.listdir(ember_data_dir)
            if f.endswith(".dat")
        ] if os.path.isdir(ember_data_dir) else []

        if not dat_files:
            logger.info(
                "No .dat vector files found — running "
                "thrember.create_vectorized_features() (this may take a while) …"
            )
            thrember.create_vectorized_features(ember_data_dir)

        X_tr, y_tr = thrember.read_vectorized_features(
            ember_data_dir, subset="train"
        )
        X_te, y_te = thrember.read_vectorized_features(
            ember_data_dir, subset="test"
        )

        X_all = np.vstack([X_tr, X_te])
        y_raw = np.concatenate([y_tr, y_te])

        mask  = y_raw != -1
        X_all = X_all[mask]
        y_raw = y_raw[mask]

        y_all = _apply_binary_labels(y_raw)

        if X_all.shape[1] < EMBER_VECTOR_SIZE:
            pad   = np.zeros(
                (X_all.shape[0], EMBER_VECTOR_SIZE - X_all.shape[1]),
                dtype=np.float32,
            )
            X_all = np.hstack([X_all, pad])
        elif X_all.shape[1] > EMBER_VECTOR_SIZE:
            X_all = X_all[:, :EMBER_VECTOR_SIZE]

        logger.info(
            f"EMBER2024 loaded — {(y_all==LABEL_BENIGN).sum():,} benign | "
            f"{(y_all==LABEL_MALWARE).sum():,} malware"
        )
        return X_all.astype(np.float32), y_all

    except ImportError:
        logger.info("thrember not found — trying JSONL fallback")
    except Exception as exc:
        logger.warning(f"thrember failed ({exc}) — trying JSONL fallback")

    # Strategy 2 — Direct JSONL loading (no .dat files required)
    # EMBER2024 JSONL files contain pre-extracted raw features that we can
    # vectorize on-the-fly using thrember's PEFeatureExtractor.
    jsonl_files = sorted([
        os.path.join(ember_data_dir, f)
        for f in (os.listdir(ember_data_dir) if os.path.isdir(ember_data_dir) else [])
        if f.endswith(".jsonl")
    ])
    if jsonl_files:
        try:
            return _load_from_jsonl(jsonl_files)
        except Exception as exc:
            logger.warning(f"JSONL loading failed ({exc}) — trying CSV fallback")

    # Strategy 3 — CSV
    candidates = [
        label_csv,
        os.path.join(ember_data_dir, "ember2024_features.csv"),
        os.path.join(ember_data_dir, "features.csv"),
        os.path.join("data", "ember2024_features.csv"),
    ]
    for path in candidates:
        if path and os.path.exists(path):
            return _load_from_csv(path)

    raise FileNotFoundError(
        "Could not load EMBER2024 data.\n"
        "Options:\n"
        "  1. pip install git+https://github.com/FutureComputing4AI/EMBER2024.git\n"
        "     then: python3 -c \"import thrember; "
        "thrember.download_dataset('<dir>'); thrember.create_vectorized_features('<dir>')\"\n"
        "  2. python export_ember_to_csv.py --ember-dir <path>\n"
        f"Searched: {ember_data_dir}"
    )


def _load_from_dat_memmap(x_train_path, y_train_path,
                          x_test_path=None, y_test_path=None,
                          max_samples=None):
    """
    Load EMBER2024 .dat feature files via numpy memmap.

    The .dat files written by thrember.create_vectorized_features() are raw
    C-order float32 arrays (X) and float32 label arrays (y).  Reading them as
    memmaps is zero-copy; only the rows selected by stratified sampling are
    pulled into RAM.

    Parameters
    ----------
    max_samples : int or None
        If set, draw at most this many labelled samples (stratified).
    """
    def _open(x_path, y_path):
        # X: float32, shape (n, EMBER_VECTOR_SIZE)
        raw_x = np.memmap(x_path, dtype=np.float32, mode="r")
        n     = raw_x.size // EMBER_VECTOR_SIZE
        X_mm  = raw_x.reshape(n, EMBER_VECTOR_SIZE)

        # y: int32  (thrember stores labels as int32: 0=benign, 1=malware, -1=unlabelled)
        Y_mm = np.memmap(y_path, dtype=np.int32, mode="r")
        if len(Y_mm) != n:
            # Fallback: try float32 and round to int
            Y_mm = np.memmap(y_path, dtype=np.float32, mode="r")
            Y_mm = np.round(Y_mm).astype(np.int32)
        return X_mm, Y_mm

    X_tr_mm, y_tr_mm = _open(x_train_path, y_train_path)
    logger.info(f"  Train memmap: {X_tr_mm.shape[0]:,} rows × {X_tr_mm.shape[1]} features")

    if x_test_path and y_test_path:
        X_te_mm, y_te_mm = _open(x_test_path, y_test_path)
        logger.info(f"  Test  memmap: {X_te_mm.shape[0]:,} rows × {X_te_mm.shape[1]} features")
    else:
        X_te_mm, y_te_mm = None, None

    # Build index arrays for labelled samples (label != -1) in each split
    tr_idx = np.where(y_tr_mm != -1)[0]
    te_idx = np.where(y_te_mm != -1)[0] if y_te_mm is not None else np.array([], dtype=np.int64)

    total_labelled = len(tr_idx) + len(te_idx)
    logger.info(f"  Labelled samples: {total_labelled:,} "
                f"(train={len(tr_idx):,}, test={len(te_idx):,})")

    # Stratified subsampling if requested
    if max_samples and total_labelled > max_samples:
        rng = np.random.default_rng(42)
        # Proportion of samples to keep from each split
        frac = max_samples / total_labelled
        n_tr = max(1, int(len(tr_idx) * frac))
        n_te = max(0, max_samples - n_tr)

        tr_idx = rng.choice(tr_idx, size=min(n_tr, len(tr_idx)), replace=False)
        tr_idx.sort()
        if len(te_idx) and n_te:
            te_idx = rng.choice(te_idx, size=min(n_te, len(te_idx)), replace=False)
            te_idx.sort()
        else:
            te_idx = np.array([], dtype=np.int64)

        logger.info(f"  Subsampled to {len(tr_idx)+len(te_idx):,} samples "
                    f"(train={len(tr_idx):,}, test={len(te_idx):,})")

    # Load only the selected rows into RAM
    X_parts = [np.array(X_tr_mm[tr_idx])]
    y_parts = [np.array(y_tr_mm[tr_idx])]
    if len(te_idx):
        X_parts.append(np.array(X_te_mm[te_idx]))
        y_parts.append(np.array(y_te_mm[te_idx]))

    X_all = np.vstack(X_parts).astype(np.float32)
    y_raw = np.concatenate(y_parts)

    # Pad / trim to EMBER_VECTOR_SIZE
    if X_all.shape[1] < EMBER_VECTOR_SIZE:
        pad   = np.zeros(
            (X_all.shape[0], EMBER_VECTOR_SIZE - X_all.shape[1]), dtype=np.float32
        )
        X_all = np.hstack([X_all, pad])
    elif X_all.shape[1] > EMBER_VECTOR_SIZE:
        X_all = X_all[:, :EMBER_VECTOR_SIZE]

    return X_all, _apply_binary_labels(y_raw)


def _apply_binary_labels(y_raw: np.ndarray) -> np.ndarray:
    """
    Map EMBER2024 binary labels (0/1) to LABEL_BENIGN / LABEL_MALWARE.
    """
    return np.where(y_raw == 1, LABEL_MALWARE, LABEL_BENIGN).astype(np.int32)


def _load_from_jsonl(jsonl_paths: list):
    """
    Load EMBER2024 JSONL files and vectorize raw features on-the-fly.

    Each JSONL line contains pre-extracted raw features (histogram, byteentropy,
    strings, general, header, section, imports, exports, datadirectories,
    richheader, authenticode, pefilewarnings) plus metadata (label, behavior,
    family).  We use thrember's PEFeatureExtractor to convert them into 2568-dim
    vectors — the same format as create_vectorized_features() would produce.
    """
    try:
        from thrember import PEFeatureExtractor
    except ImportError:
        raise ImportError(
            "thrember is required for JSONL loading. "
            "Install: pip install git+https://github.com/FutureComputing4AI/EMBER2024.git"
        )

    import json as _json

    extractor = PEFeatureExtractor()
    raw_feature_keys = [feat.name for feat in extractor.features]

    rows_X = []
    rows_y = []
    skipped = 0

    logger.info(f"Loading {len(jsonl_paths)} JSONL file(s) via thrember vectorizer …")
    for jpath in jsonl_paths:
        with open(jpath) as fh:
            for line in fh:
                try:
                    rec = _json.loads(line)
                except Exception:
                    skipped += 1
                    continue

                label = rec.get("label", -1)
                if label == -1:
                    skipped += 1
                    continue

                # Build raw features dict for thrember
                raw_feats = {k: rec[k] for k in raw_feature_keys if k in rec}
                try:
                    vec = extractor.process_raw_features(raw_feats)
                    rows_X.append(vec)
                except Exception:
                    skipped += 1
                    continue

                # Binary label: 0=benign, 1=malware
                rows_y.append(LABEL_BENIGN if label == 0 else LABEL_MALWARE)

    if not rows_X:
        raise FileNotFoundError("No valid samples found in JSONL files")

    X = np.array(rows_X, dtype=np.float32)
    y = np.array(rows_y, dtype=np.int32)

    # Pad / trim to EMBER_VECTOR_SIZE
    if X.shape[1] < EMBER_VECTOR_SIZE:
        pad = np.zeros(
            (X.shape[0], EMBER_VECTOR_SIZE - X.shape[1]), dtype=np.float32
        )
        X = np.hstack([X, pad])
    elif X.shape[1] > EMBER_VECTOR_SIZE:
        X = X[:, :EMBER_VECTOR_SIZE]

    if skipped:
        logger.info(f"Skipped {skipped:,} invalid/unlabelled records")
    logger.info(
        f"JSONL loaded — {(y==LABEL_BENIGN).sum():,} benign | "
        f"{(y==LABEL_MALWARE).sum():,} malware"
    )
    return X, y


def _load_from_csv(csv_path: str):
    """Load features + labels from a pre-exported EMBER2024 CSV."""
    import pandas as pd
    logger.info(f"Loading from CSV: {csv_path}")
    df = pd.read_csv(csv_path)

    if "label_3class" in df.columns:
        y = df["label_3class"].values
    elif "label" in df.columns:
        y = _map_string_labels(df["label"].values)
    else:
        raise ValueError("CSV must have 'label' or 'label_3class' column")

    drop = {"sha256", "label", "label_3class", "family", "subset", "tags"}
    feat_cols = [c for c in df.columns if c not in drop]
    X = df[feat_cols].values.astype(np.float32)

    # Pad / trim to EMBER_VECTOR_SIZE
    if X.shape[1] < EMBER_VECTOR_SIZE:
        pad = np.zeros(
            (X.shape[0], EMBER_VECTOR_SIZE - X.shape[1]),
            dtype=np.float32,
        )
        X = np.hstack([X, pad])
    elif X.shape[1] > EMBER_VECTOR_SIZE:
        X = X[:, :EMBER_VECTOR_SIZE]

    logger.info(f"CSV loaded — {len(X):,} samples")
    return X, y


def _map_string_labels(raw) -> np.ndarray:
    mapping = {
        "benign": LABEL_BENIGN, "0": LABEL_BENIGN,
        "malware": LABEL_MALWARE, "malicious": LABEL_MALWARE, "1": LABEL_MALWARE,
        # ransomware samples are treated as malware in the binary classifier
        "ransomware": LABEL_MALWARE, "2": LABEL_MALWARE,
    }
    return np.array([
        mapping.get(str(v).lower().strip(), LABEL_MALWARE)
        for v in raw
    ], dtype=np.int32)
