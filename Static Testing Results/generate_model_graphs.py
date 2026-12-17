#!/usr/bin/env python3
"""
generate_model_graphs.py
========================
Generate publication-quality evaluation graphs for all trained models:

  1. ROC Curve + AUC (all 4 models overlaid)
  2. Precision–Recall Curve (all 4 models overlaid)
  3. Normalized Confusion Matrix (one per model, 2×2 grid)
  4. Training vs Validation Loss (LightGBM & XGBoost learn curves)
  5. SHAP Feature Importance (top-20 features, one per model)
  6. Throughput vs Accuracy scatter plot (all 4 models)

Outputs are written to results/graphs/.

Usage
-----
  python generate_model_graphs.py --ember-dir data/ember2024
  python generate_model_graphs.py --ember-dir data/ember2024 --n-samples 100000
  python generate_model_graphs.py --skip-shap   # skip SHAP (slow for RF)
"""

import os, sys, gc, json, argparse, logging, time, warnings
import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
)
log = logging.getLogger(__name__)

EMBER_DIR   = "data/ember2024"
MODELS_DIR  = "models"
GRAPHS_DIR  = os.path.join("results", "graphs")
EMBER_VECTOR_SIZE = 2568
LABEL_BENIGN  = 0
LABEL_MALWARE = 1
LABEL_NAMES   = {0: "Benign", 1: "Malware"}

# Colour palette (consistent across plots)
COLOURS = {
    "LightGBM":    "#2196F3",   # blue
    "XGBoost":     "#4CAF50",   # green
    "CatBoost":    "#FF9800",   # orange
    "RandomForest":"#9C27B0",   # purple
}


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(description="Generate model evaluation graphs")
    p.add_argument("--ember-dir",  default=EMBER_DIR)
    p.add_argument("--models-dir", default=MODELS_DIR)
    p.add_argument("--graphs-dir", default=GRAPHS_DIR)
    p.add_argument("--n-samples",  type=int, default=200_000,
                   help="Test samples to draw for evaluation (default 200,000)")
    p.add_argument("--skip-shap",  action="store_true",
                   help="Skip SHAP plots (slow for large models / RF)")
    p.add_argument("--seed",       type=int, default=42)
    return p.parse_args()


# ══════════════════════════════════════════════════════════════════════════════
# Data loading
# ══════════════════════════════════════════════════════════════════════════════

def load_eval_data(ember_dir: str, n: int, seed: int):
    """Load n labelled samples from X_test.dat (or X_train.dat if test unavailable)."""
    xte = os.path.join(ember_dir, "X_test.dat")
    yte = os.path.join(ember_dir, "y_test.dat")
    xtr = os.path.join(ember_dir, "X_train.dat")
    ytr = os.path.join(ember_dir, "y_train.dat")

    if os.path.exists(xte) and os.path.exists(yte):
        X_mm = np.memmap(xte, dtype=np.float32, mode="r").reshape(-1, EMBER_VECTOR_SIZE)
        y_mm = np.memmap(yte, dtype=np.int32,   mode="r")
        log.info(f"Using X_test.dat ({X_mm.shape[0]:,} rows)")
    elif os.path.exists(xtr) and os.path.exists(ytr):
        X_mm = np.memmap(xtr, dtype=np.float32, mode="r").reshape(-1, EMBER_VECTOR_SIZE)
        y_mm = np.memmap(ytr, dtype=np.int32,   mode="r")
        log.info(f"Using X_train.dat tail for evaluation ({X_mm.shape[0]:,} rows)")
    else:
        raise FileNotFoundError(f"No .dat files found in {ember_dir}")

    valid = np.where(y_mm[:X_mm.shape[0]] != -1)[0]
    rng = np.random.default_rng(seed)
    if len(valid) > n:
        idx = rng.choice(valid, size=n, replace=False)
        idx.sort()
    else:
        idx = valid

    X = np.array(X_mm[idx], dtype=np.float32)
    y = np.where(np.array(y_mm[idx]) == 1, LABEL_MALWARE, LABEL_BENIGN).astype(np.int32)
    log.info(f"Eval set: {len(X):,}  "
             f"(benign={int((y==LABEL_BENIGN).sum()):,}  "
             f"malware={int((y==LABEL_MALWARE).sum()):,})")
    return X, y


# ══════════════════════════════════════════════════════════════════════════════
# Model loading & prediction
# ══════════════════════════════════════════════════════════════════════════════

def load_models(models_dir: str):
    """Load all available trained models. Returns dict name→(predict_proba_fn, predict_fn)."""
    models = {}

    # LightGBM
    lgb_path = os.path.join(models_dir, "lightgbm_classifier.txt")
    if os.path.exists(lgb_path):
        try:
            import lightgbm as lgb
            m = lgb.Booster(model_file=lgb_path)
            models["LightGBM"] = (
                lambda X, m=m: m.predict(X),           # proba
                lambda X, m=m: (m.predict(X) >= 0.5).astype(int),  # pred
                m,
            )
            log.info(f"Loaded LightGBM from {lgb_path}")
        except Exception as e:
            log.warning(f"Could not load LightGBM: {e}")

    # XGBoost
    xgb_path = os.path.join(models_dir, "xgboost_classifier.ubj")
    if os.path.exists(xgb_path):
        try:
            import xgboost as xgb
            m = xgb.Booster()
            m.load_model(xgb_path)
            models["XGBoost"] = (
                lambda X, m=m: m.predict(xgb.DMatrix(X)),
                lambda X, m=m: (m.predict(xgb.DMatrix(X)) >= 0.5).astype(int),
                m,
            )
            log.info(f"Loaded XGBoost from {xgb_path}")
        except Exception as e:
            log.warning(f"Could not load XGBoost: {e}")

    # CatBoost
    cb_path = os.path.join(models_dir, "catboost_classifier.cbm")
    if os.path.exists(cb_path):
        try:
            from catboost import CatBoostClassifier
            m = CatBoostClassifier()
            m.load_model(cb_path)
            models["CatBoost"] = (
                lambda X, m=m: m.predict_proba(X)[:, 1],
                lambda X, m=m: m.predict(X).flatten().astype(int),
                m,
            )
            log.info(f"Loaded CatBoost from {cb_path}")
        except Exception as e:
            log.warning(f"Could not load CatBoost: {e}")

    # Random Forest
    rf_path     = os.path.join(models_dir, "ransomware_classifier.pkl")
    scaler_path = os.path.join(models_dir, "feature_scaler.pkl")
    if os.path.exists(rf_path):
        try:
            import joblib
            m = joblib.load(rf_path)
            scaler = joblib.load(scaler_path) if os.path.exists(scaler_path) else None

            def _rf_proba(X, m=m, sc=scaler):
                Xs = sc.transform(X) if sc is not None else X
                return m.predict_proba(Xs)[:, 1]

            def _rf_pred(X, m=m, sc=scaler):
                Xs = sc.transform(X) if sc is not None else X
                return m.predict(Xs)

            models["RandomForest"] = (_rf_proba, _rf_pred, m)
            log.info(f"Loaded RandomForest from {rf_path}")
        except Exception as e:
            log.warning(f"Could not load RandomForest: {e}")

    if not models:
        raise RuntimeError(
            f"No models found in {models_dir}. "
            "Run train_full_optimized.py first."
        )
    return models


# ══════════════════════════════════════════════════════════════════════════════
# Graph helpers
# ══════════════════════════════════════════════════════════════════════════════

def _save(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    log.info(f"Saved → {path}")


# ── 1. ROC Curve ──────────────────────────────────────────────────────────────

def plot_roc(models, X, y, graphs_dir):
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, auc

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random (AUC=0.50)")

    for name, (proba_fn, _, _) in models.items():
        y_prob = proba_fn(X)
        fpr, tpr, _ = roc_curve(y, y_prob, pos_label=LABEL_MALWARE)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=COLOURS.get(name, None), linewidth=2,
                label=f"{name}  (AUC = {roc_auc:.4f})")

    ax.set_xlabel("False Positive Rate", fontsize=13)
    ax.set_ylabel("True Positive Rate", fontsize=13)
    ax.set_title("ROC Curve — Malware Detection", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(True, alpha=0.3)
    _save(fig, os.path.join(graphs_dir, "roc_curve.png"))
    plt.close(fig)


# ── 2. Precision–Recall Curve ─────────────────────────────────────────────────

def plot_pr_curve(models, X, y, graphs_dir):
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, average_precision_score

    fig, ax = plt.subplots(figsize=(8, 6))

    baseline = float((y == LABEL_MALWARE).sum()) / len(y)
    ax.axhline(baseline, color="k", linestyle="--", linewidth=1,
               label=f"Random baseline (AP = {baseline:.3f})")

    for name, (proba_fn, _, _) in models.items():
        y_prob = proba_fn(X)
        prec, rec, _ = precision_recall_curve(y, y_prob, pos_label=LABEL_MALWARE)
        ap = average_precision_score(y, y_prob, pos_label=LABEL_MALWARE)
        ax.plot(rec, prec, color=COLOURS.get(name, None), linewidth=2,
                label=f"{name}  (AP = {ap:.4f})")

    ax.set_xlabel("Recall", fontsize=13)
    ax.set_ylabel("Precision", fontsize=13)
    ax.set_title("Precision–Recall Curve — Malware Detection", fontsize=14, fontweight="bold")
    ax.legend(loc="upper right", fontsize=11)
    ax.grid(True, alpha=0.3)
    _save(fig, os.path.join(graphs_dir, "precision_recall_curve.png"))
    plt.close(fig)


# ── 3. Normalized Confusion Matrices ─────────────────────────────────────────

def plot_confusion_matrices(models, X, y, graphs_dir):
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix

    n_models = len(models)
    ncols = min(2, n_models)
    nrows = (n_models + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 5 * nrows))
    if n_models == 1:
        axes = np.array([[axes]])
    elif nrows == 1:
        axes = axes.reshape(1, -1)
    elif ncols == 1:
        axes = axes.reshape(-1, 1)

    labels = ["Benign", "Malware"]

    for idx, (name, (_, pred_fn, _)) in enumerate(models.items()):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]
        y_pred = pred_fn(X)
        cm = confusion_matrix(y, y_pred, normalize="true")

        im = ax.imshow(cm, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(labels, fontsize=11)
        ax.set_yticklabels(labels, fontsize=11)
        ax.set_xlabel("Predicted", fontsize=12)
        ax.set_ylabel("Actual",    fontsize=12)
        ax.set_title(f"{name}\nNormalized Confusion Matrix", fontsize=12, fontweight="bold")

        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:.3f}",
                        ha="center", va="center",
                        color="white" if cm[i, j] > 0.5 else "black",
                        fontsize=13, fontweight="bold")

    # Hide unused subplots
    for idx in range(n_models, nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row][col].set_visible(False)

    fig.suptitle("Normalized Confusion Matrices", fontsize=15, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, os.path.join(graphs_dir, "confusion_matrices.png"))
    plt.close(fig)


# ── 4. Training vs Validation Loss ───────────────────────────────────────────

def _load_meta(models_dir: str, fname: str) -> dict:
    path = os.path.join(models_dir, fname)
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def _info_card(ax, name, colour, meta: dict):
    """Render a styled summary card when per-round history is unavailable."""
    lines = [
        f"Per-round history not saved during training.",
        "",
        f"  Best iteration : {meta.get('best_iteration', 'N/A')}",
        f"  AUC-ROC        : {meta.get('auc_roc', 'N/A')}",
        f"  Accuracy       : {meta.get('accuracy', 'N/A')}",
        f"  Train samples  : {meta.get('train_size', 'N/A'):,}" if isinstance(meta.get('train_size'), int) else f"  Train samples  : {meta.get('train_size', 'N/A')}",
        f"  Train time     : {int(meta['train_time_sec']//60)}m {int(meta['train_time_sec']%60)}s" if meta.get('train_time_sec') else "",
    ]
    ax.text(0.5, 0.52, "\n".join(l for l in lines if l != ""),
            ha="center", va="center", transform=ax.transAxes,
            fontsize=11, family="monospace",
            bbox=dict(boxstyle="round,pad=0.8", facecolor=colour, alpha=0.15,
                      edgecolor=colour, linewidth=2))
    ax.text(0.5, 0.92, "No per-round data recorded",
            ha="center", va="top", transform=ax.transAxes,
            fontsize=10, color="gray", style="italic")
    ax.set_title(f"{name} — Training Summary", fontsize=12, fontweight="bold")
    ax.axis("off")


def plot_training_curves(models_dir: str, graphs_dir: str):
    """
    CatBoost: plot actual per-round AUC + Logloss from catboost_info TSV files.
    LightGBM / XGBoost: show summary info cards (per-round history requires
    saving evals_result during training, which was not done for these runs).
    """
    import matplotlib.pyplot as plt

    # ── CatBoost TSV files ────────────────────────────────────────────────────
    cb_learn = os.path.join("catboost_info", "learn_error.tsv")
    cb_test  = os.path.join("catboost_info", "test_error.tsv")
    has_cb   = os.path.exists(cb_learn) and os.path.exists(cb_test)

    cb_train_loss, cb_val_auc, cb_val_loss = [], [], []
    if has_cb:
        try:
            with open(cb_learn) as f:
                next(f)  # skip header
                for line in f:
                    parts = line.strip().split("\t")
                    cb_train_loss.append(float(parts[1]))
            with open(cb_test) as f:
                next(f)  # skip header: iter, AUC, Logloss
                for line in f:
                    parts = line.strip().split("\t")
                    cb_val_auc.append(float(parts[1]))
                    cb_val_loss.append(float(parts[2]))
            log.info(f"CatBoost TSV: {len(cb_train_loss)} rounds loaded")
        except Exception as e:
            log.warning(f"CatBoost TSV parse error: {e}")
            has_cb = False

    lgb_meta = _load_meta(models_dir, "lightgbm_meta.json")
    xgb_meta = _load_meta(models_dir, "xgboost_meta.json")
    cb_meta  = _load_meta(models_dir, "catboost_meta.json")

    # ── Layout ────────────────────────────────────────────────────────────────
    # Top row: CatBoost AUC (left) + CatBoost Logloss (right) — real curves
    # Bottom row: LightGBM info card (left) + XGBoost info card (right)
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    ax_cb_auc,  ax_cb_loss = axes[0]
    ax_lgb,     ax_xgb     = axes[1]

    rounds = list(range(len(cb_train_loss)))

    if has_cb and cb_val_auc:
        # CatBoost validation AUC
        ax_cb_auc.plot(rounds, cb_val_auc,
                       color=COLOURS["CatBoost"], linewidth=1.5, label="Val AUC")
        best_iter = cb_meta.get("best_iteration")
        if best_iter is not None and best_iter < len(cb_val_auc):
            ax_cb_auc.axvline(best_iter, color="red", linestyle="--", linewidth=1.2,
                              label=f"Best iter ({best_iter})")
            ax_cb_auc.scatter([best_iter], [cb_val_auc[best_iter]],
                              color="red", s=60, zorder=5)
        ax_cb_auc.set_xlabel("Boosting Rounds", fontsize=12)
        ax_cb_auc.set_ylabel("AUC", fontsize=12)
        ax_cb_auc.set_title("CatBoost — Validation AUC", fontsize=12, fontweight="bold")
        ax_cb_auc.legend(fontsize=11)
        ax_cb_auc.grid(True, alpha=0.3)
        ax_cb_auc.set_ylim(max(0, min(cb_val_auc) - 0.002), 1.001)

        # CatBoost train + val Logloss
        ax_cb_loss.plot(rounds, cb_train_loss,
                        color="#888888", linewidth=1.2, alpha=0.8, label="Train Logloss")
        ax_cb_loss.plot(rounds, cb_val_loss,
                        color=COLOURS["CatBoost"], linewidth=1.5, label="Val Logloss")
        if best_iter is not None and best_iter < len(cb_val_loss):
            ax_cb_loss.axvline(best_iter, color="red", linestyle="--", linewidth=1.2,
                               label=f"Best iter ({best_iter})")
        ax_cb_loss.set_xlabel("Boosting Rounds", fontsize=12)
        ax_cb_loss.set_ylabel("Logloss", fontsize=12)
        ax_cb_loss.set_title("CatBoost — Train vs Val Logloss", fontsize=12, fontweight="bold")
        ax_cb_loss.legend(fontsize=11)
        ax_cb_loss.grid(True, alpha=0.3)
    else:
        for ax in (ax_cb_auc, ax_cb_loss):
            ax.text(0.5, 0.5, "CatBoost training history not found\n(catboost_info/ missing)",
                    ha="center", va="center", transform=ax.transAxes, fontsize=12,
                    bbox=dict(boxstyle="round", facecolor="lightyellow"))
            ax.axis("off")

    # LightGBM and XGBoost info cards
    _info_card(ax_lgb, "LightGBM", COLOURS["LightGBM"],  lgb_meta)
    _info_card(ax_xgb, "XGBoost",  COLOURS["XGBoost"],   xgb_meta)

    fig.suptitle("Training Curves — EMBER2024 Models", fontsize=14, fontweight="bold")
    fig.tight_layout()
    _save(fig, os.path.join(graphs_dir, "training_curves.png"))
    plt.close(fig)


# ── 5. SHAP Feature Importance ───────────────────────────────────────────────

def plot_shap_importance(models, X, graphs_dir, top_n=20):
    """
    Compute SHAP values for each model and plot top-N mean |SHAP| values.
    Falls back to model-native feature importance for RF / if shap unavailable.
    """
    import matplotlib.pyplot as plt

    try:
        import shap
        has_shap = True
    except ImportError:
        log.warning("shap not installed (pip install shap).  "
                    "Using model-native feature importance as fallback.")
        has_shap = False

    # Use a smaller background sample for SHAP speed
    n_shap = min(2000, len(X))
    rng = np.random.default_rng(42)
    bg_idx = rng.choice(len(X), size=n_shap, replace=False)
    X_bg = X[bg_idx]

    # Feature name mapping for key EMBER2024 groups
    feature_groups = {
        range(4, 260):   "ByteHist",
        range(260, 516): "ByteEntropy",
        range(516, 524): "StringExtractor",
        range(524, 534): "GeneralFileInfo",
        range(534, 537): "COFFHeader",
        range(537, 551): "OptionalHeader",
        range(551, 558): "SectionInfo",
        range(558, 814): "ImportsInfo",
        range(814, 942): "ExportsInfo",
        range(942, 972): "DataDirectories",
        range(972, 1227):"SectionDetails",
        range(1227,1295):"DOSHeader",
        range(1295,1383):"RichHeader",
        range(1383,1471):"Authenticode",
        range(1471,1559):"PEWarnings",
    }

    def _feat_name(idx):
        for r, g in feature_groups.items():
            if idx in r:
                return f"{g}[{idx - r.start}]"
        return f"feat_{idx}"

    feat_names = [_feat_name(i) for i in range(EMBER_VECTOR_SIZE)]

    for name, (proba_fn, _, raw_model) in models.items():
        log.info(f"Computing feature importance for {name} …")
        fig, ax = plt.subplots(figsize=(10, 7))

        try:
            if has_shap and name == "LightGBM":
                import lightgbm as lgb
                explainer = shap.TreeExplainer(raw_model)
                shap_vals = explainer.shap_values(X_bg)
                if isinstance(shap_vals, list):
                    shap_vals = shap_vals[1]
                mean_abs = np.abs(shap_vals).mean(axis=0)
                top_idx  = np.argsort(mean_abs)[-top_n:][::-1]
                ax.barh([feat_names[i] for i in top_idx[::-1]],
                        mean_abs[top_idx[::-1]],
                        color=COLOURS["LightGBM"], alpha=0.85)
                ax.set_xlabel("Mean |SHAP value|", fontsize=12)

            elif has_shap and name == "XGBoost":
                import xgboost as xgb
                explainer = shap.TreeExplainer(raw_model)
                shap_vals = explainer.shap_values(X_bg)
                if isinstance(shap_vals, np.ndarray) and shap_vals.ndim == 3:
                    shap_vals = shap_vals[:, :, 1]
                mean_abs = np.abs(shap_vals).mean(axis=0)
                top_idx  = np.argsort(mean_abs)[-top_n:][::-1]
                ax.barh([feat_names[i] for i in top_idx[::-1]],
                        mean_abs[top_idx[::-1]],
                        color=COLOURS["XGBoost"], alpha=0.85)
                ax.set_xlabel("Mean |SHAP value|", fontsize=12)

            elif has_shap and name == "CatBoost":
                explainer = shap.TreeExplainer(raw_model)
                shap_vals = explainer.shap_values(X_bg)
                if isinstance(shap_vals, list):
                    shap_vals = shap_vals[1]
                mean_abs = np.abs(shap_vals).mean(axis=0)
                top_idx  = np.argsort(mean_abs)[-top_n:][::-1]
                ax.barh([feat_names[i] for i in top_idx[::-1]],
                        mean_abs[top_idx[::-1]],
                        color=COLOURS["CatBoost"], alpha=0.85)
                ax.set_xlabel("Mean |SHAP value|", fontsize=12)

            else:
                # Native feature importance fallback
                if hasattr(raw_model, "feature_importances_"):
                    imp = raw_model.feature_importances_
                elif hasattr(raw_model, "get_fscore"):
                    scores = raw_model.get_fscore()
                    imp = np.zeros(EMBER_VECTOR_SIZE)
                    for k, v in scores.items():
                        try:
                            imp[int(k.replace("f", ""))] = v
                        except Exception:
                            pass
                else:
                    imp = np.zeros(EMBER_VECTOR_SIZE)

                top_idx = np.argsort(imp)[-top_n:][::-1]
                ax.barh([feat_names[i] for i in top_idx[::-1]],
                        imp[top_idx[::-1]],
                        color=COLOURS.get(name, "#607D8B"), alpha=0.85)
                ax.set_xlabel("Feature Importance (native)", fontsize=12)

        except Exception as e:
            log.warning(f"SHAP/importance for {name} failed: {e}")
            ax.text(0.5, 0.5, f"Feature importance\nnot available\n({e})",
                    ha="center", va="center", transform=ax.transAxes, fontsize=12)

        ax.set_title(f"{name} — Top {top_n} Feature Importances\n(EMBER2024 feature groups)",
                     fontsize=13, fontweight="bold")
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        _save(fig, os.path.join(graphs_dir, f"shap_{name.lower()}.png"))
        plt.close(fig)
        gc.collect()


# ── 6. Training Time bar chart ───────────────────────────────────────────────

def plot_training_time(models_dir: str, graphs_dir: str):
    import matplotlib.pyplot as plt

    meta_files = {
        "LightGBM":    "lightgbm_meta.json",
        "XGBoost":     "xgboost_meta.json",
        "CatBoost":    "catboost_meta.json",
        "RandomForest":"ransomware_classifier_meta.json",
    }

    names, times_min, times_sec = [], [], []
    for name, fname in meta_files.items():
        path = os.path.join(models_dir, fname)
        if not os.path.exists(path):
            log.warning(f"Training time: {fname} not found, skipping {name}")
            continue
        with open(path) as f:
            meta = json.load(f)
        t = meta.get("train_time_sec")
        if t is None:
            log.warning(f"Training time: 'train_time_sec' missing in {fname}")
            continue
        names.append(name)
        times_sec.append(t)
        times_min.append(t / 60)

    if not names:
        log.warning("No training time data found — skipping training time chart.")
        return

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(names, times_min,
                  color=[COLOURS.get(n, "#607D8B") for n in names],
                  edgecolor="white", linewidth=1.2, alpha=0.9)

    for bar, t_sec in zip(bars, times_sec):
        h, m, s = int(t_sec // 3600), int((t_sec % 3600) // 60), int(t_sec % 60)
        label = f"{h}h {m}m {s}s" if h > 0 else f"{m}m {s}s"
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(times_min) * 0.01,
                label, ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.set_ylabel("Training Time (minutes)", fontsize=13)
    ax.set_title("Model Training Time Comparison\n(EMBER2024, 80/20 split)",
                 fontsize=14, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, max(times_min) * 1.15)
    fig.tight_layout()
    _save(fig, os.path.join(graphs_dir, "training_time.png"))
    plt.close(fig)


# ── 7. Throughput vs Accuracy scatter ────────────────────────────────────────

def plot_throughput_accuracy(models, X, y, graphs_dir):
    import matplotlib.pyplot as plt

    n_timing = min(10_000, len(X))
    rng = np.random.default_rng(42)
    idx = rng.choice(len(X), size=n_timing, replace=False)
    X_t = X[idx]
    y_t = y[idx]

    throughputs = {}
    accuracies  = {}

    for name, (proba_fn, pred_fn, _) in models.items():
        # Warm-up
        _ = pred_fn(X_t[:100])

        # Timed run
        t0 = time.perf_counter()
        n_runs = 5
        for _ in range(n_runs):
            y_pred = pred_fn(X_t)
        elapsed = (time.perf_counter() - t0) / n_runs

        from sklearn.metrics import accuracy_score
        acc = accuracy_score(y_t, y_pred)
        tput = n_timing / elapsed  # samples per second

        throughputs[name] = tput
        accuracies[name]  = acc
        log.info(f"{name}: acc={acc:.4f}  throughput={tput:,.0f} samples/sec")

    fig, ax = plt.subplots(figsize=(9, 6))

    for name in models:
        ax.scatter(throughputs[name], accuracies[name] * 100,
                   s=250, color=COLOURS.get(name, None),
                   label=name, zorder=5, edgecolors="white", linewidth=1.5)
        ax.annotate(
            f" {name}",
            (throughputs[name], accuracies[name] * 100),
            fontsize=11, va="center",
        )

    ax.set_xlabel("Inference Throughput (samples / second)", fontsize=13)
    ax.set_ylabel("Test Accuracy (%)", fontsize=13)
    ax.set_title("Throughput vs Accuracy — Model Comparison", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=11)

    # Add model details text box
    detail_lines = [
        f"{name}: {throughputs[name]:,.0f} samp/s  {accuracies[name]*100:.2f}%"
        for name in models
    ]
    ax.text(
        0.02, 0.02, "\n".join(detail_lines),
        transform=ax.transAxes, fontsize=9, va="bottom",
        bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8),
    )

    _save(fig, os.path.join(graphs_dir, "throughput_vs_accuracy.png"))
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    args = parse_args()
    os.makedirs(args.graphs_dir, exist_ok=True)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({
            "figure.facecolor": "white",
            "axes.facecolor":   "white",
            "axes.spines.top":  False,
            "axes.spines.right":False,
            "font.family":      "DejaVu Sans",
        })
    except ImportError:
        print("matplotlib not installed. Run:  pip install matplotlib")
        sys.exit(1)

    print("=" * 65)
    print("  RansomGuard — Model Evaluation Graphs")
    print("=" * 65)
    print(f"  Graphs dir : {args.graphs_dir}")
    print(f"  Eval samples: {args.n_samples:,}")
    print(f"  SHAP plots : {'disabled' if args.skip_shap else 'enabled'}")
    print("=" * 65 + "\n")

    # Load evaluation data
    log.info("Loading evaluation data …")
    X, y = load_eval_data(args.ember_dir, args.n_samples, args.seed)

    # Load models
    log.info("Loading trained models …")
    models = load_models(args.models_dir)
    print(f"Models loaded: {', '.join(models.keys())}\n")

    # 1. ROC Curve
    print("1/7  ROC Curve + AUC …")
    plot_roc(models, X, y, args.graphs_dir)

    # 2. Precision–Recall Curve
    print("2/7  Precision–Recall Curve …")
    plot_pr_curve(models, X, y, args.graphs_dir)

    # 3. Confusion Matrices
    print("3/7  Normalized Confusion Matrices …")
    plot_confusion_matrices(models, X, y, args.graphs_dir)

    # 4. Training Curves
    print("4/7  Training vs Validation Loss …")
    plot_training_curves(args.models_dir, args.graphs_dir)

    # 5. SHAP Feature Importance
    if args.skip_shap:
        print("5/7  SHAP Feature Importance — skipped (--skip-shap)")
    else:
        print("5/7  SHAP / Feature Importance …")
        plot_shap_importance(models, X, args.graphs_dir)

    # 6. Training Time
    print("6/7  Training Time …")
    plot_training_time(args.models_dir, args.graphs_dir)

    # 7. Throughput vs Accuracy
    print("7/7  Throughput vs Accuracy …")
    plot_throughput_accuracy(models, X, y, args.graphs_dir)

    print("\n" + "=" * 65)
    print(f"  All graphs saved to: {args.graphs_dir}/")
    print("=" * 65)
    print("\nFiles written:")
    for f in sorted(os.listdir(args.graphs_dir)):
        if f.endswith(".png"):
            fp = os.path.join(args.graphs_dir, f)
            print(f"  {fp}  ({os.path.getsize(fp)//1024} KB)")


if __name__ == "__main__":
    main()
