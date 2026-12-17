#!/bin/bash
# =========================================================
# RansomGuard Static Classifier - Experiment Runner
#
# Trains and/or evaluates the four static malware classifiers
# (LightGBM, XGBoost, CatBoost, Random Forest) on the EMBER2024
# dataset and writes results into "Static Testing Results/".
#
# Sub-commands:
#   train            Train a single classifier (default: catboost)
#   train-all        Train all four classifiers via train_full_optimized.py
#   tune             Optuna hyper-parameter search (results/best_params.json)
#   compare          Run compare_models.py against the EMBER2024 test set
#   graphs           Regenerate ROC/PR/confusion/SHAP/throughput plots
#   demo             Train CatBoost on synthetic demo data (no dataset required)
#   all              tune -> train-all -> compare -> graphs   (long run)
#
# Common flags (forwarded to the underlying Python scripts):
#   --ember-dir <path>   Override EMBER2024 dataset directory
#                        (default: data/ember2024)
#   --max-samples N      Memory cap (per-script default if omitted)
#
# Examples:
#   ./run_static_experiments.sh demo
#   ./run_static_experiments.sh train --model catboost --ember-dir data/ember2024
#   ./run_static_experiments.sh compare
#   ./run_static_experiments.sh all --ember-dir /mnt/ember2024
# =========================================================

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ ! -f "venv/bin/activate" ]; then
    echo "Virtual environment not found at $SCRIPT_DIR/venv"
    echo "Run ./setup.sh first."
    exit 1
fi

# shellcheck disable=SC1091
source venv/bin/activate
PY="$SCRIPT_DIR/venv/bin/python3"

TRAIN_DIR="$SCRIPT_DIR/Static Model Training"
TEST_DIR="$SCRIPT_DIR/Static Testing Results"
EMBER_DEFAULT="data/ember2024"

mkdir -p models results "$TEST_DIR/graphs"

CMD="${1:-demo}"
shift || true

# Parse optional flags
MODEL="catboost"
EMBER_DIR="$EMBER_DEFAULT"
EXTRA_ARGS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --model)        MODEL="$2";       shift 2 ;;
        --ember-dir)    EMBER_DIR="$2";   shift 2 ;;
        *)              EXTRA_ARGS+=("$1"); shift ;;
    esac
done

DATA_FLAG=(--ember-dir "$EMBER_DIR")
if [ ! -d "$EMBER_DIR" ]; then
    if [ "$CMD" != "demo" ] && [ "$CMD" != "graphs" ]; then
        echo "WARN: EMBER2024 dataset directory '$EMBER_DIR' not found."
        echo "      Either pass --ember-dir <path> or use the 'demo' command."
    fi
fi

run_train_one() {
    local model="$1"
    local script
    case "$model" in
        catboost) script="train_catboost.py" ;;
        lightgbm) script="train_lightgbm.py" ;;
        xgboost)  script="train_xgboost.py" ;;
        rf|randomforest) script="train_model.py" ;;
        *)
            echo "Unknown model '$model'. Choose: catboost | lightgbm | xgboost | rf"
            exit 1 ;;
    esac
    echo "=== Training $model ($script) ==="
    "$PY" "$TRAIN_DIR/$script" "${DATA_FLAG[@]}" "${EXTRA_ARGS[@]}"
}

case "$CMD" in
    demo)
        echo "=== CatBoost - synthetic demo data ==="
        "$PY" "$TRAIN_DIR/train_catboost.py" --demo "${EXTRA_ARGS[@]}"
        ;;
    train)
        run_train_one "$MODEL"
        ;;
    train-all)
        echo "=== Training all four classifiers (train_full_optimized.py) ==="
        "$PY" "$TRAIN_DIR/train_full_optimized.py" "${DATA_FLAG[@]}" --skip-tuning "${EXTRA_ARGS[@]}"
        ;;
    tune)
        echo "=== Optuna hyperparameter search ==="
        "$PY" "$TRAIN_DIR/optuna_tune.py" "${DATA_FLAG[@]}" "${EXTRA_ARGS[@]}"
        ;;
    compare)
        echo "=== Comparing all trained models on EMBER2024 test set ==="
        "$PY" "$TEST_DIR/compare_models.py" \
            "${DATA_FLAG[@]}" \
            --out "$TEST_DIR/model_comparison.csv" \
            "${EXTRA_ARGS[@]}"
        ;;
    graphs)
        echo "=== Generating evaluation graphs ==="
        "$PY" "$TEST_DIR/generate_model_graphs.py" \
            "${DATA_FLAG[@]}" \
            --graphs-dir "$TEST_DIR/graphs" \
            "${EXTRA_ARGS[@]}"
        ;;
    all)
        echo "=== Full pipeline: tune -> train-all -> compare -> graphs ==="
        "$PY" "$TRAIN_DIR/optuna_tune.py"          "${DATA_FLAG[@]}" "${EXTRA_ARGS[@]}"
        "$PY" "$TRAIN_DIR/train_full_optimized.py" "${DATA_FLAG[@]}" "${EXTRA_ARGS[@]}"
        "$PY" "$TEST_DIR/compare_models.py"        "${DATA_FLAG[@]}" \
              --out "$TEST_DIR/model_comparison.csv" "${EXTRA_ARGS[@]}"
        "$PY" "$TEST_DIR/generate_model_graphs.py" "${DATA_FLAG[@]}" \
              --graphs-dir "$TEST_DIR/graphs" "${EXTRA_ARGS[@]}"
        ;;
    -h|--help|help)
        sed -n '2,30p' "$0"
        ;;
    *)
        echo "Unknown command: $CMD"
        echo "Try: ./run_static_experiments.sh help"
        exit 1 ;;
esac

echo ""
echo "Done. Outputs:"
echo "  models/                          - trained classifiers"
echo "  Static Testing Results/          - graphs, comparison CSV, logs"
