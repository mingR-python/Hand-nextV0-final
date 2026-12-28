set -eu
source ~/dexsuite-env/bin/activate
export LD_LIBRARY_PATH=/usr/lib/wsl/lib PYTHONPATH=.:/home/zhong/il_probe_dir OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m py_compile probe_upright_holdout.py
check(){
 log=outputs/paired_yaw_v1/runtime_pilot_v2/scan_$1.log
 SCAN=$1 python -u probe_upright_holdout.py > "$log" 2>&1 || { tail -12 "$log"; return 1; }
 grep "True" "$log" | grep TEST | head; tail -1 "$log"
}
check near & pid=$!
check far
wait "$pid"
