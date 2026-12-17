#!/bin/bash
# =========================================================
# RansomGuard Email Shield - Run Gateway
# Boots the venv and starts EmailGatewayMain.py
#   * SMTP listener on port 25  (intercepts attachments)
#   * Flask Brain on 127.0.0.1:5000  (static + ML + decision engine)
#
# Port 25 requires CAP_NET_BIND_SERVICE / root.  Either run with sudo:
#   sudo ./run_gateway.sh
# or grant the venv python the capability once:
#   sudo setcap CAP_NET_BIND_SERVICE=+eip "$(readlink -f venv/bin/python3)"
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

echo "============================================================"
echo "  RansomGuard Email Shield"
echo "  venv : $SCRIPT_DIR/venv"
echo "  app  : EmailGatewayMain.py"
echo "============================================================"

# Use the venv's python explicitly so root invocations still pick the venv libs.
exec "$SCRIPT_DIR/venv/bin/python3" EmailGatewayMain.py "$@"
