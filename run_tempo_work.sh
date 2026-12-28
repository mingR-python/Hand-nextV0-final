#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ~/dexsuite-env/bin/activate
export LD_LIBRARY_PATH=/usr/lib/wsl/lib PYTHONPATH=.:/home/zhong/il_probe_dir OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
root=outputs/paired_yaw_v1/tempo_screen/work60
mkdir "$root"
python -u probe_tempo_energy.py smoke >"$root/smoke.log" 2>&1 || { tail -30 "$root/smoke.log"; exit 1; }
echo 'Complete physical-work smoke pair verified'
rc=0
for i in 0 2; do
    python -u probe_tempo_energy.py shard --shard "$i" >"$root/shard$i.log" 2>&1 & a=$!
    j=$((i+1))
    python -u probe_tempo_energy.py shard --shard "$j" >"$root/shard$j.log" 2>&1 & b=$!
    wait "$a" || { tail -30 "$root/shard$i.log"; rc=1; }
    wait "$b" || { tail -30 "$root/shard$j.log"; rc=1; }
    (( rc == 0 )) || exit "$rc"
done
python probe_tempo_energy.py summary
