#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if ! command -v python3 >/dev/null 2>&1; then
    echo "[ERROR] python3 was not found. Install Python 3.10, 3.11, or 3.12."
    exit 1
fi

python3 - <<'PY'
import sys
if not ((3, 10) <= sys.version_info[:2] <= (3, 12)):
    raise SystemExit("[ERROR] Python 3.10-3.12 is required.")
print("Python:", sys.version.split()[0])
PY

if [[ ! -x .venv-linux/bin/python ]]; then
    echo "[1/2] Creating .venv-linux..."
    python3 -m venv .venv-linux
fi

echo "[2/2] Installing runtime dependencies..."
.venv-linux/bin/python -m pip install --upgrade pip
.venv-linux/bin/python -m pip install -r requirements-linux.txt

echo "Linux environment is ready. Run: ./run_linux.sh"
