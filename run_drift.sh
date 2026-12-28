set -eu
source ~/dexsuite-env/bin/activate
export LD_LIBRARY_PATH=/usr/lib/wsl/lib PYTHONPATH=.:/home/zhong/il_probe_dir OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m py_compile trace_slot_drift.py
while pgrep -f '^python -u resume_carry_development.py shard' >/dev/null; do sleep 10; done
python resume_carry_development.py summary
run(){ python -u trace_slot_drift.py "$1" > "outputs/paired_yaw_v1/adaptive_carry_v3/drift_$1.log" 2>&1 || { tail -15 "outputs/paired_yaw_v1/adaptive_carry_v3/drift_$1.log"; return 1; }; }
run 0 & pid=$!
run 1
wait "$pid"
grep DRIFT outputs/paired_yaw_v1/adaptive_carry_v3/drift_*.log
