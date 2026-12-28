#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source ~/dexsuite-env/bin/activate
export LD_LIBRARY_PATH=/usr/lib/wsl/lib PYTHONPATH=.:/home/zhong/il_probe_dir OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=outputs/paired_yaw_v1/full
mkdir "$out"
for mode in bc ppo; do
    opts=()
    if [[ $mode == ppo ]]; then opts=(--yaw-checkpoint outputs/paired_yaw_v1/model/actor.pt); fi
    python -u -m scripts.sorting_pick_place --task sorting_shape_color --device cpu --seeds 211 212 213 214 215 216 --layout-seeds outputs/canonical_layouts.json --yaw-policy "$mode" "${opts[@]}" --output "$out/$mode" >"$out/$mode.log" 2>&1 || { tail -20 "$out/$mode.log"; exit 1; }
done
python pair_audit.py "$out" --modes bc ppo
