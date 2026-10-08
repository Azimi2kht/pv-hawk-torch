#!/usr/bin/env bash
# M5/10-vCPU CPU profile. First merge cpu-m5-settings.yml into your group settings.
# Rerun the benchmark on other hardware rather than assuming these values are best.
set -euo pipefail
if [ "$#" -ne 1 ]; then
  echo "Usage: bash benchmarks/run_cpu_m5.sh /path/to/workdir" >&2
  exit 2
fi
repo_dir=$(cd "$(dirname "$0")/.." && pwd)
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=2
export OPENCV_FOR_THREADS_NUM=8
export CUDA_VISIBLE_DEVICES=-1
exec python "$repo_dir/main.py" "$1"
