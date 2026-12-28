#!/usr/bin/env bash
# Run six disjoint paired batches. Two workers at a time limit Genesis memory use.
set -euo pipefail
cd "$(dirname "$0")"
source ~/dexsuite-env/bin/activate
export LD_LIBRARY_PATH=/usr/lib/wsl/lib PYTHONPATH=.:/home/zhong/il_probe_dir OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
root=outputs/paired_yaw_v1/holdout120
model=outputs/paired_yaw_v1/model/actor.pt
python - "$root" "$model" <<'PY'
import hashlib, json, sys
from pathlib import Path
root, model = map(Path, sys.argv[1:])
previous = json.loads((root.parent/'full/ppo/summary.json').read_text())
for path, field in [(Path(previous['checkpoint']), 'checkpoint_sha256'), (model, 'yaw_sha256')]:
    if hashlib.sha256(path.read_bytes()).hexdigest() != previous[field]:
        raise SystemExit(f'Frozen checkpoint changed: {path}')
layouts = json.loads((root/'layouts.json').read_text())
if set(map(int,layouts)) != set(range(912000, 912120)) or len(set(layouts.values())) != 120:
    raise SystemExit('Incomplete or duplicate holdout layouts')
for i in range(6):
    folder = root/f'batch{i}'
    folder.mkdir()
    with (folder/'layouts.json').open('x') as f:
        json.dump({str(s): layouts[str(s)] for s in range(912000+i*20, 912020+i*20)}, f)
PY
run_batch() {
    local i=$1 folder="$root/batch$1" mode
    local -a seeds opts modes=(bc ppo)
    mapfile -t seeds < <(seq "$((912000+i*20))" "$((912019+i*20))")
    if ((i % 2)); then modes=(ppo bc); fi
    for mode in "${modes[@]}"; do
        opts=()
        if [[ $mode == ppo ]]; then opts=(--yaw-checkpoint "$model"); fi
        python -u -m scripts.sorting_pick_place --task sorting_shape_color --device cpu \
            --seeds "${seeds[@]}" --layout-seeds "$folder/layouts.json" --yaw-policy "$mode" \
            "${opts[@]}" --output "$folder/$mode" >"$folder/$mode.log" 2>&1 || {
                echo "Batch $i: $mode failed"; tail -20 "$folder/$mode.log"; return 1;
            }
    done
    python pair_audit.py "$folder" --canonical "$folder/layouts.json" --modes bc ppo >"$folder/audit.log" 2>&1 || {
        echo "Batch $i: audit failed"; tail -20 "$folder/audit.log"; return 1;
    }
    echo "Batch $i: 20 pairs audited"
}
rc=0
for i in 0 2 4; do
    run_batch "$i" & a=$!
    run_batch "$((i+1))" & b=$!
    wait "$a" || rc=1
    wait "$b" || rc=1
done
if ((rc)); then exit "$rc"; fi
python summarize_yaw_holdout.py "$root"
