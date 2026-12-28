#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
export LD_LIBRARY_PATH=/usr/lib/wsl/lib PYTHONPATH=.:/home/zhong/il_probe_dir OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source /home/zhong/dexsuite-env/bin/activate
exec python -u yaw_ppo.py "$@"
