set -eu
source ~/dexsuite-env/bin/activate
export LD_LIBRARY_PATH=/usr/lib/wsl/lib PYTHONPATH=.:/home/zhong/il_probe_dir OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m py_compile probe_upright_v2.py
check(){
 log=outputs/paired_yaw_v1/runtime_pilot_v2/roll_$1.log
 PROFILE=$1 python -u probe_upright_v2.py > "$log" 2>&1 || { tail -12 "$log"; return 1; }
 grep 'POSE 12' "$log" | head -2; tail -1 "$log"
}
check natural & pid=$!
check extra
wait "$pid"
