#!/usr/bin/env bash
# 同一 seed、同一 layout、同一分支跑 N 次，检验场景级可复现性。
set -eu
cd /mnt/d/02_开发/灵巧手/work/Hand-nextV0
source ~/dexsuite-env/bin/activate
export LD_LIBRARY_PATH=/usr/lib/wsl/lib PYTHONPATH=.:/home/zhong/il_probe_dir OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out="outputs/$1"; seeds="$2"; n="$3"
mkdir "$out"
for i in $(seq 1 "$n"); do
  python -u -m scripts.sorting_pick_place --task sorting_shape_color --seeds $seeds \
    --device cpu --layout-seeds outputs/layouts_plus_221.json --output "$out/run$i" \
    >"$out/run$i.log" 2>&1 || echo "run$i FAILED"
done
