#!/bin/bash

# =========================================================
# RansomGuard Email Shield - Gateway-Only Setup
#
# Lightweight installer. Installs the minimum set of packages
# required by EmailGatewayMain.py + the shipped pretrained
# CatBoost model. Does NOT install the training stack
# (LightGBM, XGBoost, Optuna, SHAP, matplotlib, thrember,
# huggingface_hub, pyarrow, datasets) - use ./setup.sh if you
# want to retrain or run the static-classifier experiments.
# =========================================================

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "============================================================"
echo "  RansomGuard Email Shield - Gateway-only Setup"
echo "  Project dir: $SCRIPT_DIR"
echo "============================================================"
echo ""

# -------------------------------
# 1) Check Python
# -------------------------------
echo "[1/5] Checking Python installation..."
if ! command -v python3 &> /dev/null; then
    echo "Python 3 not found. Please install Python 3.8 or higher."
    exit 1
fi
if ! dpkg -s python3-venv &> /dev/null; then
    echo "python3-venv not found. Installing..."
    sudo apt update && sudo apt install python3-venv -y
fi
PYTHON_VERSION=$(python3 --version | cut -d' ' -f2 | cut -d'.' -f1,2)
echo "Python $PYTHON_VERSION found"
echo ""

# -------------------------------
# 2) Virtual environment (always activated)
# -------------------------------
echo "[2/5] Setting up virtual environment..."
if [ -f "venv/bin/activate" ]; then
    echo "Virtual environment already exists - reusing."
else
    python3 -m venv venv
    echo "Virtual environment created at $SCRIPT_DIR/venv"
fi
# shellcheck disable=SC1091
source venv/bin/activate
echo "Virtual environment activated"
echo ""

PIP="$SCRIPT_DIR/venv/bin/pip"
PYTHON="$SCRIPT_DIR/venv/bin/python3"

# -------------------------------
# 3) System libraries (minimal)
# -------------------------------
echo "[3/5] Installing system libraries..."
if ! dpkg -s libmagic1 &> /dev/null && ! dpkg -s libmagic1t64 &> /dev/null; then
    sudo apt-get update -qq && sudo apt-get install -y libmagic1
fi
echo "libmagic1 OK"
echo ""

# -------------------------------
# 4) Python packages (gateway runtime only)
# -------------------------------
echo "[4/5] Installing gateway runtime packages..."
$PIP install --upgrade pip --quiet --no-cache-dir

# Only what EmailGatewayMain.py + modules/ + excel_logger.py actually import.
# Skipped vs full setup.sh:
#   lightgbm, xgboost, optuna, shap, matplotlib
#   pyarrow, huggingface_hub, datasets, thrember (+ signify/oscrypto patches)
#   yara-python (not used by the gateway code path)
# --no-cache-dir keeps the pip cache from re-bloating.
$PIP install --no-cache-dir \
    "Flask>=3.0.0" \
    "Werkzeug>=3.0.1" \
    "aiosmtpd>=1.4.4" \
    "requests>=2.31.0" \
    "numpy>=1.26.2" \
    "pandas>=2.1.4" \
    "scikit-learn>=1.5.1" \
    "joblib>=1.3.2" \
    "catboost>=1.2.5" \
    "pefile>=2024.8.26" \
    "python-magic>=0.4.27" \
    "openpyxl>=3.1.0" \
    "email-validator>=2.1.0" \
    "python-dateutil>=2.8.2"

# Verify
echo ""
echo "Verifying critical imports..."
$PYTHON - <<'PYEOF'
import sys
required = {
    "flask":    "Flask",
    "aiosmtpd": "aiosmtpd (SMTP gateway)",
    "sklearn":  "scikit-learn",
    "numpy":    "numpy",
    "pandas":   "pandas",
    "joblib":   "joblib",
    "openpyxl": "openpyxl",
    "pefile":   "pefile",
    "requests": "requests",
    "catboost": "catboost",
    "magic":    "python-magic",
}
all_ok = True
for pkg, label in required.items():
    try:
        __import__(pkg)
        print(f"  OK  {label}")
    except ImportError as e:
        print(f"  FAIL {label} -- {e}")
        all_ok = False
sys.exit(0 if all_ok else 1)
PYEOF
echo ""

# -------------------------------
# 5) Directories + pretrained model check
# -------------------------------
echo "[5/5] Finalising setup..."
mkdir -p logs models quarantine

if [ -f "models/catboost_classifier.cbm" ]; then
    echo "Pretrained CatBoost model present - gateway ready"
else
    echo "WARN: models/catboost_classifier.cbm not found."
    echo "      Gateway will run in static-only mode."
    echo "      Train one with the full installer:  ./setup.sh"
fi
echo ""

echo "============================================================"
echo "  Gateway-only setup complete!"
echo "============================================================"
echo ""
echo "  Start the gateway:"
echo "    sudo ./run_gateway.sh"
echo ""
echo "  Need to train/retrain? Use the full installer:"
echo "    ./setup.sh"
echo "============================================================"
