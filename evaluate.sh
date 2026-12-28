#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export LD_LIBRARY_PATH=/usr/lib/wsl/lib PYTHONPATH=.:/home/zhong/il_probe_dir OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source ~/dexsuite-env/bin/activate
out=outputs/${1:?new_run_name}; mkdir "$out"
layouts=outputs/canonical_layouts.json
shift
run(){ local mode=$1; shift; python -u -m scripts.sorting_pick_place --task sorting_shape_color --seeds 211 212 213 214 215 216 --device cpu --layout-seeds "$layouts" --output "$out/$mode" "$@" >"$out/$mode.log" 2>&1 || { tail -15 "$out/$mode.log"; return 1; }; }
run bc "$@" & a=$!
run rule --recovery "$@" & b=$!
run next --recovery --yaw-policy ppo --yaw-checkpoint outputs/pilot/yaw_2.pt --yaw-device cuda "$@" & c=$!
rc=0; for pid in "$a" "$b" "$c"; do wait "$pid" || rc=1; done; test "$rc" = 0
python audit.py "$out"
