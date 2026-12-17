#!/usr/bin/env python3
"""
optuna_tune.py
==============
Bayesian hyperparameter search (via Optuna TPE) for all 4 classifiers on
the EMBER2024 dataset.

Phase 1 — Tuning (Optuna, N trials per model)
  Loads TUNE_N stratified samples from X_train.dat, splits 80/20, and runs
  Optuna trials.  Each trial trains the model on 80 % and evaluates AUC-ROC
  on the 20 % hold-out.  AUC-ROC is chosen because it separates benign /
  malware detection quality better than raw accuracy on this dataset.

Phase 2 — Summary
  Prints the best hyperparameters found for each model and saves them to
  results/best_params.json  (ready to paste into tune_and_retrain.py).

Usage
-----
  python optuna_tune.py
  python optuna_tune.py --tune-samples 200000 --n-trials 20
  python optuna_tune.py --models lgb xgb          # tune only these two
  python optuna_tune.py --ember-dir data/ember2024 --n-trials 40
"""

import os, sys, gc, json, argparse, logging, warnings
import numpy as np

warnings.filterwarnings("ignore")
os.environ["OPTUNA_LOGGING_LEVEL"] = "WARNING"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modules.ml_classifier import EMBER_VECTOR_SIZE, LABEL_BENIGN, LABEL_MALWARE

import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
)
log = logging.getLogger(__name__)

RESULTS_DIR = "results"
TUNE_N      = 200_000   # 200K samples ≈ 2 GB, representative and fast enough
N_TRIALS    = 30        # Optuna trials per model (good balance of quality vs speed)


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(description="Optuna hyperparameter tuning for EMBER2024 classifiers")
    p.add_argument("--ember-dir",    default="data/ember2024")
    p.add_argument("--tune-samples", type=int, default=TUNE_N,
                   help=f"Stratified rows to load for tuning (default {TUNE_N:,})")
    p.add_argument("--n-trials",     type=int, default=N_TRIALS,
                   help=f"Optuna trials per model (default {N_TRIALS}; more = better params)")
    p.add_argument("--models",       nargs="+",
                   choices=["lgb", "xgb", "cb", "rf"], default=["lgb", "xgb", "cb", "rf"],
                   help="Which models to tune (default: all four)")
    p.add_argument("--seed",         type=int, default=42)
    return p.parse_args()


# ══════════════════════════════════════════════════════════════════════════════
# Data loading
# ══════════════════════════════════════════════════════════════════════════════

def load_tuning_data(ember_dir: str, n: int, seed: int):
    """Return (X_tr, y_tr, X_val, y_val) from a stratified sample."""
    x_path = os.path.join(ember_dir, "X_train.dat")
    y_path = os.path.join(ember_dir, "y_train.dat")

    X_mm = np.memmap(x_path, dtype=np.float32, mode="r").reshape(-1, EMBER_VECTOR_SIZE)
    y_mm = np.memmap(y_path, dtype=np.int32,   mode="r")
    n_total = X_mm.shape[0]

    valid = np.where(y_mm[:n_total] != -1)[0]
    rng   = np.random.default_rng(seed)
    if len(valid) > n:
        idx = rng.choice(valid, size=n, replace=False)
        idx.sort()
    else:
        idx = valid

    log.info(f"Loading {len(idx):,} samples …")
    X = np.array(X_mm[idx], dtype=np.float32)
    y = np.where(np.array(y_mm[idx]) == 1, LABEL_MALWARE, LABEL_BENIGN).astype(np.int32)

    split = int(0.8 * len(X))
    X_tr, y_tr   = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    log.info(f"  Train: {len(X_tr):,}  Val: {len(X_val):,}")
    log.info(f"  Malware rate — train: {y_tr.mean():.3f}  val: {y_val.mean():.3f}")
    return X_tr, y_tr, X_val, y_val


# ══════════════════════════════════════════════════════════════════════════════
# Objective helpers
# ══════════════════════════════════════════════════════════════════════════════

def _auc(y_true, scores):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y_true, scores)


def _spw(y_tr):
    """Scale-pos-weight: ratio of negatives to positives."""
    n_pos = int((y_tr == LABEL_MALWARE).sum())
    n_neg = int((y_tr == LABEL_BENIGN).sum())
    return n_neg / max(n_pos, 1)


# ══════════════════════════════════════════════════════════════════════════════
# ── LightGBM ──────────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

def tune_lgb(X_tr, y_tr, X_val, y_val, n_trials, seed):
    import lightgbm as lgb

    spw = _spw(y_tr)

    def objective(trial):
        # max_bin is a Dataset-level param — must build a fresh Dataset per trial
        max_bin = trial.suggest_int("max_bin", 128, 512)
        dtrain  = lgb.Dataset(X_tr, label=y_tr, params={"max_bin": max_bin},
                              free_raw_data=False)
        params = {
            "objective":        "binary",
            "metric":           "auc",
            "verbosity":        -1,
            "n_jobs":           -1,
            "seed":             seed,
            "scale_pos_weight": spw,
            # ── parameters Optuna will tune ──
            "num_leaves":        trial.suggest_int("num_leaves", 127, 1023, log=True),
            "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
            "feature_fraction":  trial.suggest_float("feature_fraction", 0.6, 1.0),
            "bagging_fraction":  trial.suggest_float("bagging_fraction", 0.6, 1.0),
            "bagging_freq":      trial.suggest_int("bagging_freq", 1, 10),
            "lambda_l1":         trial.suggest_float("lambda_l1", 1e-4, 5.0, log=True),
            "lambda_l2":         trial.suggest_float("lambda_l2", 1e-4, 5.0, log=True),
            "max_bin":           max_bin,
            "path_smooth":       trial.suggest_float("path_smooth", 0.0, 1.0),
        }
        dval = lgb.Dataset(X_val, label=y_val, reference=dtrain)
        model = lgb.train(
            params, dtrain,
            num_boost_round=2000,
            valid_sets=[dval],
            callbacks=[
                lgb.early_stopping(stopping_rounds=50, verbose=False),
                lgb.log_evaluation(-1),
            ],
        )
        trial.set_user_attr("best_iteration", model.best_iteration)
        scores = model.predict(X_val)
        return _auc(y_val, scores)

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best = study.best_trial
    log.info(f"  LGB best AUC: {best.value:.6f}")
    return {
        "objective":        "binary",
        "metric":           "auc",
        "verbosity":        -1,
        "n_jobs":           -1,
        "seed":             seed,
        **best.params,
    }


# ══════════════════════════════════════════════════════════════════════════════
# ── XGBoost ───────────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

def tune_xgb(X_tr, y_tr, X_val, y_val, n_trials, seed):
    import xgboost as xgb

    spw    = _spw(y_tr)
    dtrain = xgb.DMatrix(X_tr, label=y_tr)
    dval   = xgb.DMatrix(X_val)

    def objective(trial):
        params = {
            "objective":        "binary:logistic",
            "eval_metric":      "auc",
            "tree_method":      "hist",
            "device":           "cpu",
            "nthread":          -1,
            "seed":             seed,
            "scale_pos_weight": spw,
            # ── parameters Optuna will tune ──
            "max_depth":        trial.suggest_int("max_depth", 5, 12),
            "eta":              trial.suggest_float("eta", 0.01, 0.2, log=True),
            "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "colsample_bylevel":trial.suggest_float("colsample_bylevel", 0.6, 1.0),
            "gamma":            trial.suggest_float("gamma", 1e-4, 2.0, log=True),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 15),
            "alpha":            trial.suggest_float("alpha", 1e-4, 5.0, log=True),
            "lambda":           trial.suggest_float("lambda", 1e-4, 5.0, log=True),
        }
        model = xgb.train(
            params, dtrain,
            num_boost_round=2000,
            evals=[(dval, "val")],
            early_stopping_rounds=50,
            verbose_eval=False,
        )
        trial.set_user_attr("best_iteration", model.best_iteration)
        scores = model.predict(dval)
        return _auc(y_val, scores)

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best = study.best_trial
    log.info(f"  XGB best AUC: {best.value:.6f}")
    return {
        "objective":        "binary:logistic",
        "eval_metric":      "auc",
        "tree_method":      "hist",
        "device":           "cpu",
        "nthread":          -1,
        "seed":             seed,
        **best.params,
    }


# ══════════════════════════════════════════════════════════════════════════════
# ── CatBoost ──────────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

def tune_cb(X_tr, y_tr, X_val, y_val, n_trials, seed):
    from catboost import CatBoostClassifier

    def objective(trial):
        cfg = {
            "loss_function":      "Logloss",
            "eval_metric":        "AUC",
            "auto_class_weights": "Balanced",
            "random_seed":        seed,
            "verbose":            False,
            "thread_count":       -1,
            # ── parameters Optuna will tune ──
            "depth":              trial.suggest_int("depth", 6, 12),
            "learning_rate":      trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "iterations":         trial.suggest_int("iterations", 300, 2000),
            "l2_leaf_reg":        trial.suggest_float("l2_leaf_reg", 1.0, 20.0),
            "border_count":       trial.suggest_int("border_count", 64, 255),
            "bagging_temperature":trial.suggest_float("bagging_temperature", 0.0, 2.0),
            "random_strength":    trial.suggest_float("random_strength", 0.1, 5.0),
            "min_data_in_leaf":   trial.suggest_int("min_data_in_leaf", 1, 50),
        }
        model = CatBoostClassifier(**cfg)
        model.fit(X_tr, y_tr, eval_set=(X_val, y_val), verbose=False,
                  early_stopping_rounds=50)
        scores = model.predict_proba(X_val)[:, 1]
        return _auc(y_val, scores)

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best = study.best_trial
    log.info(f"  CB  best AUC: {best.value:.6f}")
    return {
        "loss_function":      "Logloss",
        "eval_metric":        "AUC",
        "auto_class_weights": "Balanced",
        "random_seed":        seed,
        "verbose":            False,
        "thread_count":       -1,
        **best.params,
    }


# ══════════════════════════════════════════════════════════════════════════════
# ── Random Forest ─────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

def tune_rf(X_tr, y_tr, X_val, y_val, n_trials, seed):
    from sklearn.ensemble import RandomForestClassifier

    def objective(trial):
        max_depth_choice = trial.suggest_categorical("max_depth_choice", ["none", "bounded"])
        max_depth = None if max_depth_choice == "none" else trial.suggest_int("max_depth", 10, 50)

        max_features_choice = trial.suggest_categorical(
            "max_features", ["sqrt", "log2", "0.15", "0.20", "0.25"]
        )
        max_features = (
            float(max_features_choice) if max_features_choice[0].isdigit()
            else max_features_choice
        )

        cfg = {
            "n_estimators":    trial.suggest_int("n_estimators", 100, 500),
            "max_depth":       max_depth,
            "max_features":    max_features,
            "min_samples_leaf":trial.suggest_int("min_samples_leaf", 1, 10),
            "min_samples_split":trial.suggest_int("min_samples_split", 2, 20),
            "class_weight":    "balanced",
            "random_state":    seed,
            "n_jobs":          -1,
        }
        model = RandomForestClassifier(**cfg)
        model.fit(X_tr, y_tr)
        scores = model.predict_proba(X_val)[:, 1]
        auc    = _auc(y_val, scores)
        del model
        gc.collect()
        return auc

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best = study.best_trial
    log.info(f"  RF  best AUC: {best.value:.6f}")

    # Reconstruct a clean cfg dict from best params
    p = best.params
    max_depth_choice = p.get("max_depth_choice", "none")
    max_depth = None if max_depth_choice == "none" else p.get("max_depth")

    mf = p.get("max_features", "sqrt")
    max_features = float(mf) if mf[0].isdigit() else mf

    return {
        "n_estimators":     p["n_estimators"],
        "max_depth":        max_depth,
        "max_features":     max_features,
        "min_samples_leaf": p["min_samples_leaf"],
        "min_samples_split":p["min_samples_split"],
        "class_weight":     "balanced",
        "random_state":     seed,
        "n_jobs":           -1,
        "_best_auc":        best.value,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

MODEL_TUNERS = {
    "lgb": ("LightGBM",     tune_lgb),
    "xgb": ("XGBoost",      tune_xgb),
    "cb":  ("CatBoost",     tune_cb),
    "rf":  ("Random Forest", tune_rf),
}


def main():
    args = parse_args()
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 70)
    print("  Optuna Hyperparameter Search — EMBER2024 (4 classifiers)")
    print("=" * 70)
    print(f"  Tuning samples : {args.tune_samples:,}")
    print(f"  Trials / model : {args.n_trials}")
    print(f"  Models         : {', '.join(args.models)}")
    print(f"  Optimising     : AUC-ROC on 20 %% hold-out")
    print("=" * 70 + "\n")

    X_tr, y_tr, X_val, y_val = load_tuning_data(
        args.ember_dir, args.tune_samples, args.seed
    )

    best_params = {}

    for key in args.models:
        name, tuner = MODEL_TUNERS[key]
        print(f"\n{'─' * 60}")
        print(f"  Tuning {name}  ({args.n_trials} Optuna trials) …")
        print(f"{'─' * 60}")
        params = tuner(X_tr, y_tr, X_val, y_val, args.n_trials, args.seed)
        best_params[name] = params
        gc.collect()

    # ── Save results ──────────────────────────────────────────────────────────
    out_path = os.path.join(RESULTS_DIR, "best_params.json")
    with open(out_path, "w") as f:
        json.dump(best_params, f, indent=2)
    log.info(f"\nBest params saved → {out_path}")

    # ── Print summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  Best Hyperparameters Found")
    print("=" * 70)
    for name, params in best_params.items():
        auc = params.pop("_best_auc", None)
        header = f"  {name}"
        if auc is not None:
            header += f"   (AUC-ROC = {auc:.6f})"
        print(header)
        for k, v in params.items():
            if k.startswith("_"):
                continue
            print(f"    {k:<24} = {v}")
        print()

    print(f"Full params saved to: {out_path}")
    print("=" * 70)
    print("\nNext step: run  python tune_and_retrain.py --skip-tuning")
    print("  (after copying these params into the BEST_* dicts at the top of that file)")


if __name__ == "__main__":
    main()
