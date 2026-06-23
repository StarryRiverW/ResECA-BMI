#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [[ ! -x .venv-linux/bin/python ]]; then
    echo "[ERROR] Run ./setup_linux.sh first."
    exit 1
fi
if [[ ! -f best_inference.pt ]]; then
    echo "[ERROR] best_inference.pt was not found. Keep the supplied model in this folder."
    exit 1
fi
if [[ -e release/FaceBMI-linux ]]; then
    echo "[ERROR] release/FaceBMI-linux already exists. Rename it before rebuilding."
    exit 1
fi

echo "[1/2] Installing PyInstaller..."
.venv-linux/bin/python -m pip install -r requirements-build.txt

echo "[2/2] Building the Linux application..."
.venv-linux/bin/python -m PyInstaller \
    --distpath release \
    --workpath build/linux \
    FaceBMI-linux.spec

echo "Build completed: release/FaceBMI-linux/FaceBMI"
