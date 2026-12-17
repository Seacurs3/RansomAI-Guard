#!/bin/bash

# =========================================================
# RansomGuard Email Shield - Automated Setup (Linux/Ubuntu)
# Installs the Python venv + every system / Python dependency
# required by EmailGatewayMain.py (the SMTP gateway + Flask brain).
# =========================================================

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "============================================================"
echo "  RansomGuard Email Shield - Automated Setup"
echo "  Project dir: $SCRIPT_DIR"
echo "============================================================"
echo ""

# -------------------------------
# 1) Check Python
# -------------------------------
echo "[1/6] Checking Python installation..."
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
# 2) Virtual environment
# -------------------------------
echo "[2/6] Setting up virtual environment..."
if [ -f "venv/bin/activate" ]; then
    echo "Virtual environment already exists - reusing."
else
    python3 -m venv venv
    echo "Virtual environment created at $SCRIPT_DIR/venv"
fi
echo ""

# -------------------------------
# 3) Activate venv
# -------------------------------
echo "[3/6] Activating virtual environment..."
# shellcheck disable=SC1091
source venv/bin/activate
echo "Virtual environment activated"
echo ""

# Use explicit venv paths throughout to avoid PATH ambiguity in subshells
PIP="$SCRIPT_DIR/venv/bin/pip"
PYTHON="$SCRIPT_DIR/venv/bin/python3"

# -------------------------------
# 4) System libraries
# -------------------------------
echo "[4/6] Installing system libraries..."

# libmagic1 - MIME type detection
if ! dpkg -s libmagic1 &> /dev/null && ! dpkg -s libmagic1t64 &> /dev/null; then
    sudo apt-get update -qq && sudo apt-get install -y libmagic1
fi
echo "libmagic1 OK"

# libssl-dev + openssl - required by thrember for libcrypto (EMBER2024 feature extraction)
if ! dpkg -s libssl-dev &> /dev/null; then
    sudo apt-get update -qq && sudo apt-get install -y libssl-dev openssl
fi
echo "libssl-dev / openssl OK"

# git - required for pip git+ installs
if ! command -v git &> /dev/null; then
    sudo apt-get install -y git
fi
echo "git OK"
echo ""

# -------------------------------
# 5) Python packages
# -------------------------------
echo "[5/6] Installing Python packages..."
echo ""
$PIP install --upgrade pip --quiet

# Core packages required by EmailGatewayMain.py
echo "Installing core packages (Flask, aiosmtpd, classifiers, PE analysis)..."
$PIP install --quiet \
    "Flask>=3.0.0" \
    "aiosmtpd>=1.4.4" \
    "requests>=2.31.0" \
    "numpy>=1.26.2" \
    "pandas>=2.1.4" \
    "joblib>=1.3.2" \
    "openpyxl>=3.1.0" \
    "pyarrow>=14.0.0" \
    "huggingface_hub>=0.20.0" \
    "datasets>=2.14.0" \
    "scikit-learn>=1.5.1" \
    "lightgbm>=4.3.0" \
    "catboost>=1.2.5" \
    "xgboost>=2.0.0" \
    "pefile>=2024.8.26" \
    "python-magic>=0.4.27" \
    "yara-python>=4.5.0" \
    "email-validator>=2.1.0" \
    "Werkzeug>=3.0.1" \
    "python-dateutil>=2.8.2"
echo "Core packages installed"
echo ""

# thrember (EMBER2024 feature extraction). Optional - if it fails we fall back
# to the Parquet/JSONL loader.
echo "Installing thrember (EMBER2024 feature extraction)..."
$PIP install --quiet git+https://github.com/FutureComputing4AI/EMBER2024.git || \
    echo "thrember install failed - JSONL fallback will be used"

# Pin signify==0.7.0 (thrember needs SignedPEFile, removed in signify >= 0.8)
$PIP install --quiet --force-reinstall "signify==0.7.0" || true

# Re-apply oscrypto OpenSSL 3.x patch LAST - any --force-reinstall above can
# pull released oscrypto from PyPI and overwrite the patched version.
$PIP install --quiet --force-reinstall \
    "oscrypto @ git+https://github.com/wbond/oscrypto.git@d5f3437ed24257895ae1edd9e503cfb352e635a8" || true

# requirements.txt (legacy versions - install last and then re-pin anything we need newer)
if [ -f requirements.txt ]; then
    echo "Installing requirements.txt..."
    $PIP install --quiet -r requirements.txt || echo "requirements.txt had errors - continuing"

    # Restore versions that requirements.txt may have downgraded
    PEFILE_VER=$($PYTHON -c "import pefile; print(pefile.__version__)" 2>/dev/null || echo "")
    if [ "$PEFILE_VER" = "2023.2.7" ]; then
        $PIP install --quiet --force-reinstall "pefile>=2024.8.26"
    fi

    SKLEARN_OK=$($PYTHON -c "
import sklearn
v = tuple(int(x) for x in sklearn.__version__.split('.')[:2])
print('ok' if v >= (1, 5) else 'downgraded')
" 2>/dev/null || echo "downgraded")
    if [ "$SKLEARN_OK" = "downgraded" ]; then
        $PIP install --quiet --force-reinstall "scikit-learn>=1.5.1"
    fi

    # Re-pin signify then re-patch oscrypto (order matters)
    SIGNIFY_OK=$($PYTHON -c "from signify.authenticode import SignedPEFile; print('ok')" 2>/dev/null || echo "")
    if [ "$SIGNIFY_OK" != "ok" ]; then
        $PIP install --quiet --force-reinstall "signify==0.7.0"
    fi

    OSCRYPTO_OK=$($PYTHON -c "import oscrypto" 2>/dev/null && echo "ok" || echo "")
    if [ "$OSCRYPTO_OK" != "ok" ]; then
        $PIP install --quiet --force-reinstall \
            "oscrypto @ git+https://github.com/wbond/oscrypto.git@d5f3437ed24257895ae1edd9e503cfb352e635a8"
    fi
fi
echo ""

# Verify critical imports
echo "Verifying critical imports..."
$PYTHON - <<'PYEOF'
import sys
required = {
    "flask":           "Flask",
    "aiosmtpd":        "aiosmtpd (SMTP gateway)",
    "sklearn":         "scikit-learn",
    "numpy":           "numpy",
    "joblib":          "joblib",
    "openpyxl":        "openpyxl (Excel logging)",
    "pefile":          "pefile (PE analysis)",
    "requests":        "requests (threat intel)",
    "catboost":        "catboost",
    "lightgbm":        "lightgbm",
}
optional = {
    "thrember": "thrember (EMBER2024 feature extraction)",
    "xgboost":  "xgboost",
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
for pkg, label in optional.items():
    try:
        __import__(pkg)
        print(f"  OK  {label}")
    except Exception as e:
        print(f"  WARN {label} (optional) -- {e}")
sys.exit(0 if all_ok else 1)
PYEOF
echo ""

# -------------------------------
# 6) Initialise directories + verify pretrained model
# -------------------------------
echo "[6/6] Finalising setup..."
mkdir -p logs models quarantine

if [ -f "models/catboost_classifier.cbm" ]; then
    echo "Pretrained CatBoost model present (models/catboost_classifier.cbm) - gateway ready"
else
    echo "WARN: models/catboost_classifier.cbm not found."
    echo "      The gateway will run in static-only mode until the model is trained."
    echo "      To train: ./run_static_experiments.sh   (or see README_STATIC_CLASSIFIER.md)"
fi
echo ""

# -------------------------------
# Complete
# -------------------------------
echo "============================================================"
echo "  Setup complete!"
echo "============================================================"
echo ""
echo "  To start the SMTP gateway + Flask brain:"
echo "    ./run_gateway.sh"
echo ""
echo "  To run the static-classifier training/testing experiments:"
echo "    ./run_static_experiments.sh"
echo ""
echo "  Manual venv activation (any new shell):"
echo "    source venv/bin/activate"
echo "============================================================"
