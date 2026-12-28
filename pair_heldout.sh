#!/usr/bin/env bash
# 留出集配对：不使用 canonical_layouts.json，让两路各自按 seed 采样布局，
# 再由 pair_audit.py 验证两边确实落在同一个 layout_seed 和同一组初始坐标上。
set -eu
cd /mnt/d/02_开发/灵巧手/work/Hand-nextV0
source ~/dexsuite-env/bin/activate
export LD_LIBRARY_PATH=/usr/lib/wsl/lib PYTHONPATH=.:/home/zhong/il_probe_dir OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out="outputs/$1"; shift
seeds="$1"; shift
mkdir "$out"
run(){
  local mode=$1; shift
  python -u -m scripts.sorting_pick_place --task sorting_shape_color \
    --seeds $seeds --device "${DEVICE:-cpu}" --output "$out/$mode" "$@" \
    >"$out/$mode.log" 2>&1 || { echo "FAILED $mode" >"$out/$mode.FAILED"; tail -20 "$out/$mode.log"; return 1; }
}
run bc "$@" & a=$!
run rule --recovery "$@" & b=$!
rc=0
for pid in "$a" "$b"; do wait "$pid" || rc=1; done
exit "$rc"
