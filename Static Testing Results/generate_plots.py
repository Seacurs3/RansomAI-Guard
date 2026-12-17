#!/usr/bin/env python3
"""
generate_plots.py
Post-training visualization suite for RansomAI-Guard EMBER2024.

Plots generated (saved to results/plots/):
  1. roc_curve.png               — ROC + AUC for all models
  2. pr_curve.png                — Precision-Recall curve for all models
  3. confusion_matrices.png      — Normalized confusion matrices
  4. train_val_loss.png          — Staged train vs validation log-loss
  5. shap_feature_importance.png — Grouped SHAP feature importance
  6. throughput_vs_accuracy.png  — Inference throughput vs accuracy scatter

Usage:
  python generate_plots.py                # runs immediately with existing models
  python generate_plots.py --watch        # waits for optuna + retrain to finish first
"""

import argparse
import gc
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

BASE   = Path(__file__).parent
MODELS = BASE / "models"
DATA   = BASE / "data"
PLOTS  = BASE / "results" / "plots"
PARAMS = BASE / "results" / "best_params.json"

EMBER_VECTOR_SIZE = 2568

MODEL_COLORS = {
    "LightGBM":     "#2196F3",
    "XGBoost":      "#FF9800",
    "CatBoost":     "#9C27B0",
    "RandomForest": "#4CAF50",
}

# EMBER2024 thrember v3 feature layout
FEATURE_GROUPS = [
    ("Core/Entropy",    0,    4),
    ("ByteHistogram",   4,  260),
    ("ByteEntropyHist", 260, 516),
    ("StringExtractor", 516, 524),
    ("GeneralFileInfo", 524, 534),
    ("COFF Header",     534, 537),
    ("Optional Header", 537, 551),
    ("SectionInfo",     551, 558),
    ("ImportsInfo",     558, 814),
    ("ExportsInfo",     814, 942),
    ("DataDirectories", 942, 972),
    ("SectionDetails",  972, 1227),
    ("DOSHeader",      1227, 1295),
    ("RichHeader",     1295, 1383),
    ("Authenticode",   1383, 1471),
    ("ParseWarnings",  1471, 1559),
    ("Remaining",      1559, 2568),
]


# ── Data loading ──────────────────────────────────────────────────────────────

def _sample_mmap(x_path, y_path, n, rng):
    X_mm = np.memmap(x_path, dtype=np.float32, mode="r").reshape(-1, EMBER_VECTOR_SIZE)
    y_mm = np.memmap(y_path, dtype=np.float32, mode="r")
    valid = np.where(y_mm != -1)[0]
    idx   = rng.choice(valid, size=min(n, len(valid)), replace=False)
    idx.sort()
    return X_mm[idx].copy(), y_mm[idx].astype(np.int32).copy()


def load_data(n_test=50_000, n_loss=25_000, seed=42):
    """
    Returns:
        X_test, y_test          — for ROC / PR / CM / throughput (50k)
        X_tr, y_tr, X_val, y_val — for train/val loss curve (n_loss, 80/20 split)
    """
    rng = np.random.default_rng(seed)
    print("  Loading test sample …")
    X_test, y_test = _sample_mmap(DATA / "X_test.dat", DATA / "y_test.dat", n_test, rng)
    print("  Loading train sample for loss curves …")
    X_all, y_all = _sample_mmap(DATA / "X_train.dat", DATA / "y_train.dat", n_loss, rng)
    split = int(0.8 * len(X_all))
    return X_test, y_test, X_all[:split], y_all[:split], X_all[split:], y_all[split:]


# ── Model loading ─────────────────────────────────────────────────────────────

def load_models():
    import lightgbm as lgb
    import xgboost as xgb
    from catboost import CatBoostClassifier
    import joblib

    models = {}

    path = MODELS / "lightgbm_classifier.txt"
    if path.exists():
        print("  Loading LightGBM …")
        models["LightGBM"] = lgb.Booster(model_file=str(path))

    path = MODELS / "xgboost_classifier.ubj"
    if path.exists():
        print("  Loading XGBoost …")
        m = xgb.Booster()
        m.load_model(str(path))
        models["XGBoost"] = m

    path = MODELS / "catboost_classifier.cbm"
    if path.exists():
        print("  Loading CatBoost …")
        m = CatBoostClassifier()
        m.load_model(str(path))
        models["CatBoost"] = m

    path = MODELS / "ransomware_classifier.pkl"
    if path.exists():
        print("  Loading RandomForest (large — may take a moment) …")
        models["RandomForest"] = joblib.load(path)

    return models


# ── Prediction helper ─────────────────────────────────────────────────────────

def predict_proba(name, model, X):
    import xgboost as xgb
    if name == "LightGBM":
        return model.predict(X)
    elif name == "XGBoost":
        return model.predict(xgb.DMatrix(X))
    elif name == "CatBoost":
        return model.predict_proba(X)[:, 1]
    elif name == "RandomForest":
        return model.predict_proba(X)[:, 1]


# ── Style helpers ─────────────────────────────────────────────────────────────

def _style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": "#0F1117",
        "axes.facecolor":   "#1A1D27",
        "axes.edgecolor":   "#3A3D4D",
        "axes.labelcolor":  "#E0E0E0",
        "axes.titlecolor":  "#FFFFFF",
        "axes.grid":        True,
        "grid.color":       "#2A2D3D",
        "grid.linewidth":   0.7,
        "xtick.color":      "#B0B0B0",
        "ytick.color":      "#B0B0B0",
        "text.color":       "#E0E0E0",
        "legend.facecolor": "#1A1D27",
        "legend.edgecolor": "#3A3D4D",
        "legend.labelcolor":"#E0E0E0",
        "font.family":      "DejaVu Sans",
        "font.size":        10,
    })


# ── Plot 1: ROC curves ────────────────────────────────────────────────────────

def plot_roc(models, X, y):
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, auc

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.plot([0, 1], [0, 1], color="#555", lw=1, ls="--", label="Random  (AUC = 0.500)")

    for name, model in models.items():
        proba = predict_proba(name, model, X)
        fpr, tpr, _ = roc_curve(y, proba)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=MODEL_COLORS[name], lw=2.2,
                label=f"{name}  (AUC = {roc_auc:.4f})")

    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curve — All Models (EMBER2024)", fontsize=14, fontweight="bold", pad=12)
    ax.legend(loc="lower right", fontsize=10)
    fig.tight_layout()
    out = PLOTS / "roc_curve.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"  Saved {out.name}")
    return fig


# ── Plot 2: Precision-Recall curves ──────────────────────────────────────────

def plot_pr(models, X, y):
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, average_precision_score

    fig, ax = plt.subplots(figsize=(8, 7))
    baseline = float(y.mean())
    ax.axhline(baseline, color="#555", lw=1, ls="--",
               label=f"No-skill  (AP = {baseline:.3f})")

    for name, model in models.items():
        proba = predict_proba(name, model, X)
        prec, rec, _ = precision_recall_curve(y, proba)
        ap = average_precision_score(y, proba)
        ax.plot(rec, prec, color=MODEL_COLORS[name], lw=2.2,
                label=f"{name}  (AP = {ap:.4f})")

    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("Precision-Recall Curve — All Models (EMBER2024)", fontsize=14,
                 fontweight="bold", pad=12)
    ax.legend(loc="upper right", fontsize=10)
    fig.tight_layout()
    out = PLOTS / "pr_curve.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"  Saved {out.name}")
    return fig


# ── Plot 3: Normalized confusion matrices ─────────────────────────────────────

def plot_confusion(models, X, y):
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    from sklearn.metrics import confusion_matrix

    n = len(models)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))
    if n == 1:
        axes = [axes]

    class_labels = ["Benign", "Malware"]

    for ax, (name, model) in zip(axes, models.items()):
        proba = predict_proba(name, model, X)
        pred  = (proba >= 0.5).astype(int)
        cm_raw  = confusion_matrix(y, pred)
        cm_norm = cm_raw.astype(float) / cm_raw.sum(axis=1, keepdims=True)

        im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1, aspect="auto")

        for i in range(2):
            for j in range(2):
                text_color = "white" if cm_norm[i, j] > 0.55 else "#E0E0E0"
                ax.text(j, i,
                        f"{cm_norm[i, j]:.3f}\n({cm_raw[i, j]:,})",
                        ha="center", va="center",
                        color=text_color, fontsize=12, fontweight="bold")

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels([f"Pred {l}" for l in class_labels], fontsize=10)
        ax.set_yticklabels([f"True {l}" for l in class_labels], fontsize=10)
        ax.set_title(name, fontsize=13, fontweight="bold", pad=10)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))

    fig.suptitle("Normalized Confusion Matrices (EMBER2024)",
                 fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = PLOTS / "confusion_matrices.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"  Saved {out.name}")
    return fig


# ── Plot 4: Training vs Validation loss (staged) ──────────────────────────────

def plot_train_val_loss(models, X_tr, y_tr, X_val, y_val):
    """
    Uses staged/incremental prediction (no retraining) to show how
    log-loss evolves as more trees are added to the ensemble.
    """
    import matplotlib.pyplot as plt
    import xgboost as xgb
    from sklearn.metrics import log_loss

    n = len(models)
    cols = min(n, 2)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 5 * rows))
    axes = np.array(axes).flatten()

    dm_tr  = None
    dm_val = None

    for ax, (name, model) in zip(axes, models.items()):
        color = MODEL_COLORS[name]
        print(f"    Staged eval: {name} …")

        if name == "LightGBM":
            n_trees = model.num_trees()
            step    = max(10, n_trees // 40)
            steps   = list(range(step, n_trees + 1, step))
            if steps[-1] != n_trees:
                steps.append(n_trees)
            tr_loss, val_loss = [], []
            for n_iter in steps:
                p_tr  = model.predict(X_tr,  num_iteration=n_iter)
                p_val = model.predict(X_val, num_iteration=n_iter)
                tr_loss.append(log_loss(y_tr,  p_tr))
                val_loss.append(log_loss(y_val, p_val))
            xlabel = "Boosting Rounds"

        elif name == "XGBoost":
            if dm_tr is None:
                dm_tr  = xgb.DMatrix(X_tr)
                dm_val = xgb.DMatrix(X_val)
            n_trees = model.num_boosted_rounds()
            step    = max(10, n_trees // 40)
            steps   = list(range(step, n_trees + 1, step))
            if steps[-1] != n_trees:
                steps.append(n_trees)
            tr_loss, val_loss = [], []
            for n_iter in steps:
                p_tr  = model.predict(dm_tr,  iteration_range=(0, n_iter))
                p_val = model.predict(dm_val, iteration_range=(0, n_iter))
                tr_loss.append(log_loss(y_tr,  p_tr))
                val_loss.append(log_loss(y_val, p_val))
            xlabel = "Boosting Rounds"

        elif name == "CatBoost":
            n_trees = model.tree_count_
            step    = max(10, n_trees // 40)
            steps   = list(range(step, n_trees + 1, step))
            if steps[-1] != n_trees:
                steps.append(n_trees)
            tr_loss, val_loss = [], []
            for n_iter in steps:
                p_tr  = model.predict(X_tr,  prediction_type="Probability",
                                      ntree_end=n_iter)[:, 1]
                p_val = model.predict(X_val, prediction_type="Probability",
                                      ntree_end=n_iter)[:, 1]
                tr_loss.append(log_loss(y_tr,  p_tr))
                val_loss.append(log_loss(y_val, p_val))
            xlabel = "Boosting Rounds"

        elif name == "RandomForest":
            estimators = model.estimators_
            n_est = len(estimators)
            step  = max(1, n_est // 30)
            steps = list(range(step, n_est + 1, step))
            if steps[-1] != n_est:
                steps.append(n_est)
            # cache all individual tree predictions once
            print(f"      Caching {n_est} tree predictions …")
            tr_preds_all  = np.stack([t.predict_proba(X_tr)[:, 1]  for t in estimators])
            val_preds_all = np.stack([t.predict_proba(X_val)[:, 1] for t in estimators])
            tr_loss, val_loss = [], []
            for n_iter in steps:
                p_tr  = tr_preds_all[:n_iter].mean(axis=0)
                p_val = val_preds_all[:n_iter].mean(axis=0)
                tr_loss.append(log_loss(y_tr,  p_tr))
                val_loss.append(log_loss(y_val, p_val))
            del tr_preds_all, val_preds_all
            gc.collect()
            xlabel = "Trees (estimators)"

        ax.plot(steps, tr_loss,  color=color, lw=2.2, label="Train")
        ax.plot(steps, val_loss, color=color, lw=2.2, ls="--", alpha=0.8, label="Validation")
        ax.fill_between(steps, tr_loss, val_loss, alpha=0.08, color=color)
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel("Log Loss", fontsize=11)
        ax.set_title(f"{name}", fontsize=13, fontweight="bold")
        ax.legend(fontsize=10)

    # hide any unused subplot panels
    for ax in axes[len(models):]:
        ax.set_visible(False)

    fig.suptitle("Train vs Validation Log Loss — Staged Evaluation (EMBER2024)",
                 fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = PLOTS / "train_val_loss.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"  Saved {out.name}")
    return fig


# ── Plot 5: SHAP feature importance (grouped) ─────────────────────────────────

def plot_shap(models, X_background, X_explain, n_explain=1_000):
    """
    Computes SHAP values via TreeExplainer for each model, groups features
    by EMBER section, and plots mean |SHAP| per group as a grouped bar chart.
    """
    import matplotlib.pyplot as plt
    import shap

    rng = np.random.default_rng(0)
    idx = rng.choice(len(X_explain), size=min(n_explain, len(X_explain)), replace=False)
    X_s = X_explain[idx]

    fig, ax = plt.subplots(figsize=(15, 7))
    x_pos  = np.arange(len(FEATURE_GROUPS))
    n_mod  = len(models)
    bar_w  = 0.8 / n_mod
    offsets = np.linspace(-(n_mod - 1) / 2 * bar_w, (n_mod - 1) / 2 * bar_w, n_mod)

    for offset, (name, model) in zip(offsets, models.items()):
        print(f"    Computing SHAP for {name} …")
        try:
            if name == "RandomForest":
                bg = X_background[rng.choice(len(X_background), size=min(200, len(X_background)),
                                              replace=False)]
                explainer = shap.TreeExplainer(model, bg, check_additivity=False)
                sv = explainer.shap_values(X_s, check_additivity=False)
            else:
                explainer = shap.TreeExplainer(model)
                sv = explainer.shap_values(X_s)

            # For binary classification some libs return list [neg_class, pos_class]
            if isinstance(sv, list):
                sv = sv[1]
            sv = np.abs(sv)                    # shape (n_explain, 2568)
            mean_abs = sv.mean(axis=0)         # shape (2568,)

            group_vals = np.array([mean_abs[s:e].sum() for _, s, e in FEATURE_GROUPS])

            bars = ax.bar(x_pos + offset, group_vals, width=bar_w,
                          color=MODEL_COLORS[name], label=name, alpha=0.87,
                          edgecolor="#0F1117", linewidth=0.4)

        except Exception as exc:
            print(f"      SHAP failed for {name}: {exc}")

    group_labels = [g[0] for g in FEATURE_GROUPS]
    ax.set_xticks(x_pos)
    ax.set_xticklabels(group_labels, rotation=40, ha="right", fontsize=9)
    ax.set_ylabel("Sum of Mean |SHAP Value|", fontsize=12)
    ax.set_title("SHAP Feature Group Importance — All Models (EMBER2024)",
                 fontsize=14, fontweight="bold", pad=12)
    ax.legend(fontsize=11)
    fig.tight_layout()
    out = PLOTS / "shap_feature_importance.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"  Saved {out.name}")
    return fig


# ── Plot 6: Throughput vs Accuracy scatter ────────────────────────────────────

def plot_throughput_accuracy(models, X, y, n_bench=10_000):
    import matplotlib.pyplot as plt
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

    X_b = X[:n_bench]
    y_b = y[:n_bench]

    records = []
    N_RUNS  = 3

    for name, model in models.items():
        times = []
        for _ in range(N_RUNS):
            t0 = time.perf_counter()
            proba = predict_proba(name, model, X_b)
            times.append(time.perf_counter() - t0)
        elapsed    = min(times)
        throughput = n_bench / elapsed
        pred       = (proba >= 0.5).astype(int)
        acc  = accuracy_score(y_b, pred)
        f1   = f1_score(y_b, pred)
        aucs = roc_auc_score(y_b, proba)
        records.append((name, throughput, acc, f1, aucs))
        print(f"    {name:<14}  {throughput:>10,.0f} samp/s  "
              f"acc={acc:.4f}  f1={f1:.4f}  auc={aucs:.4f}")

    fig, ax = plt.subplots(figsize=(10, 7))
    for name, tput, acc, f1, aucs in records:
        ax.scatter(tput, acc * 100, s=280, color=MODEL_COLORS[name],
                   edgecolors="#E0E0E0", linewidths=0.8, zorder=5, label=name)
        ax.annotate(
            f"  {name}\n  AUC={aucs:.4f}\n  F1={f1:.4f}",
            xy=(tput, acc * 100),
            fontsize=9.5, color="#E0E0E0", va="center",
        )

    ax.set_xscale("log")
    ax.set_xlabel("Inference Throughput  (samples / second, log scale)", fontsize=12)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title("Throughput vs Accuracy Trade-off (EMBER2024)",
                 fontsize=14, fontweight="bold", pad=12)
    ax.legend(fontsize=11)
    fig.tight_layout()
    out = PLOTS / "throughput_vs_accuracy.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"  Saved {out.name}")
    return fig


# ── Watch mode ────────────────────────────────────────────────────────────────

def _wait_for_training(poll_secs=60):
    """Poll until optuna best_params.json appears, signalling tuning is done."""
    print(f"Watch mode: polling every {poll_secs}s for {PARAMS} …")
    while not PARAMS.exists():
        print(f"  [{time.strftime('%H:%M:%S')}] Still running — sleeping {poll_secs}s …")
        time.sleep(poll_secs)
    print(f"  [{time.strftime('%H:%M:%S')}] best_params.json found — tuning complete!")
    # Give tune_and_retrain a moment to finish writing model files
    # (user should run this script after tune_and_retrain completes)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="RansomAI-Guard visualization suite")
    parser.add_argument("--watch",      action="store_true",
                        help="Wait for optuna to finish before generating plots")
    parser.add_argument("--n-test",     type=int, default=50_000,
                        help="Test samples for ROC/PR/CM/throughput (default 50k)")
    parser.add_argument("--n-loss",     type=int, default=25_000,
                        help="Train samples for loss curve (default 25k)")
    parser.add_argument("--n-shap",     type=int, default=1_000,
                        help="Samples for SHAP computation (default 1000)")
    args = parser.parse_args()

    PLOTS.mkdir(parents=True, exist_ok=True)

    print("=" * 62)
    print("  RansomAI-Guard — Post-Training Visualization Suite")
    print("=" * 62)

    if args.watch:
        _wait_for_training()

    import matplotlib
    matplotlib.use("Agg")
    _style()

    print("\n[1/3] Loading data …")
    X_test, y_test, X_tr, y_tr, X_val, y_val = load_data(
        n_test=args.n_test, n_loss=args.n_loss
    )
    print(f"  Test:  {X_test.shape}   Train: {X_tr.shape}   Val: {X_val.shape}")

    print("\n[2/3] Loading models …")
    models = load_models()
    if not models:
        print("ERROR: No models found in models/. Run tune_and_retrain.py first.")
        sys.exit(1)
    print(f"  Loaded: {list(models.keys())}")

    print("\n[3/3] Generating plots …\n")

    print("→ [1/6] ROC curves")
    plot_roc(models, X_test, y_test)

    print("→ [2/6] Precision-Recall curves")
    plot_pr(models, X_test, y_test)

    print("→ [3/6] Confusion matrices")
    plot_confusion(models, X_test, y_test)

    print("→ [4/6] Train vs Validation loss (staged evaluation)")
    plot_train_val_loss(models, X_tr, y_tr, X_val, y_val)

    print("→ [5/6] SHAP feature importance")
    plot_shap(models, X_tr, X_test, n_explain=args.n_shap)

    print("→ [6/6] Throughput vs Accuracy")
    plot_throughput_accuracy(models, X_test, y_test)

    import matplotlib.pyplot as plt
    plt.close("all")

    print(f"\nAll 6 plots saved to  {PLOTS}/")
    print("Done!")


if __name__ == "__main__":
    main()
