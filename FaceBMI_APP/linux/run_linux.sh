#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [[ ! -x .venv-linux/bin/python ]]; then
    echo "[ERROR] Run ./setup_linux.sh first."
    exit 1
fi

exec .venv-linux/bin/python bmi_app.py
