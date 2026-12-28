#!/usr/bin/env bash
# 同布局配对：bc(原版) / rule(恢复+新重试序) 两路，强制共用 canonical_layouts.json。
# 全新输出目录；不覆盖旧结果；失败也保留日志。
set -eu
cd /mnt/d/02_开发/灵巧手/work/Hand-nextV0
source ~/dexsuite-env/bin/activate
export LD_LIBRARY_PATH=/usr/lib/wsl/lib PYTHONPATH=.:/home/zhong/il_probe_dir OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out="outputs/$1"; shift
mkdir "$out"
layouts=outputs/canonical_layouts.json
run(){
  local mode=$1; shift
  python -u -m scripts.sorting_pick_place --task sorting_shape_color \
    --seeds 211 212 213 214 215 216 --device "${DEVICE:-cpu}" \
    --layout-seeds "$layouts" --output "$out/$mode" "$@" \
    >"$out/$mode.log" 2>&1 || { echo "FAILED $mode" >"$out/$mode.FAILED"; tail -20 "$out/$mode.log"; return 1; }
}
run bc "$@" & a=$!
run rule --recovery "$@" & b=$!
rc=0
for pid in "$a" "$b"; do wait "$pid" || rc=1; done
exit "$rc"
