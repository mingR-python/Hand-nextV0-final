#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
export PYTHONPATH=".:${IL_PROBE_DIR:-$PWD/il_probe}"  # 默认使用仓库内 il_probe，也可用 IL_PROBE_DIR 覆盖
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
export PYOPENGL_PLATFORM=egl LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=4
python -m scripts.sorting_pick_place --device "${DEVICE:-cpu}" --seeds "${SEEDS:-211}" \
  --task sorting_shape_color \
  --checkpoint outputs/sorting_grasps/bc-t-act-comparison-0.3.8/train/bc-t.pt \
  --output "outputs/sorting_pick_place/demo-$(date +%s)" --video "$@"
