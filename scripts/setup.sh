#!/usr/bin/env bash
# Run from any directory. Full setup is the default; --core omits 3D mapping.
set -euo pipefail
PVHAWK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PVHAWK_ROOT"
PVHAWK_CORE=0
PVHAWK_SYSTEM=1
PVHAWK_WEIGHTS=1
for argument in "$@"; do
    case "$argument" in
        --core) PVHAWK_CORE=1 ;;
        --skip-system) PVHAWK_SYSTEM=0 ;;
        --skip-weights) PVHAWK_WEIGHTS=0 ;;
        *) echo "Usage: bash scripts/setup.sh [--core] [--skip-system] [--skip-weights]"; exit 2 ;;
    esac
done
if [[ ! -x .venv/bin/python ]]; then
    if command -v uv >/dev/null 2>&1; then
        uv venv --python 3.12 --seed .venv
    else
        PVHAWK_PYTHON="${PVHAWK_PYTHON:-python3.12}"
        if ! command -v "$PVHAWK_PYTHON" >/dev/null 2>&1; then
            echo "Install Python 3.12 with venv support, or uv, then rerun. You may also set PVHAWK_PYTHON=python3.11."
            exit 1
        fi
        "$PVHAWK_PYTHON" -m venv .venv
    fi
fi
.venv/bin/python -c 'import sys; assert (3, 10) <= sys.version_info[:2] < (3, 13), "Use Python 3.10–3.12"'
if ! .venv/bin/python -m pip --version >/dev/null 2>&1; then
    .venv/bin/python -m ensurepip --upgrade
fi
if [[ "$PVHAWK_CORE" == 0 && "$PVHAWK_SYSTEM" == 1 ]]; then
    sudo apt-get update
    sudo apt-get install -y build-essential cmake pkg-config git python3-dev \
        libeigen3-dev libgoogle-glog-dev libgflags-dev libopencv-dev \
        libsuitesparse-dev libceres-dev liblapack-dev libglew-dev \
        qtbase5-dev libqglviewer-dev-qt5
fi
.venv/bin/python -m pip install --upgrade pip setuptools wheel
.venv/bin/python -m pip install -e .
if [[ "$PVHAWK_CORE" == 0 ]]; then
    .venv/bin/python scripts/install_native.py
fi
if [[ "$PVHAWK_WEIGHTS" == 1 ]]; then
    .venv/bin/python -m pvhawk_torch.download_weights --model all
fi
.venv/bin/python -m pip check
echo "Setup complete. Activate with: source .venv/bin/activate"
