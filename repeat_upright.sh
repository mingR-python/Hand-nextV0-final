set -eu
source ~/dexsuite-env/bin/activate
export LD_LIBRARY_PATH=/usr/lib/wsl/lib PYTHONPATH=.:/home/zhong/il_probe_dir OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m py_compile upright_sorter.py
check(){
 log=outputs/paired_yaw_v1/runtime_pilot_v2/repeat_far_$1.log
 TRIAL=$1 PROFILE=far python -u upright_sorter.py > "$log" 2>&1 || { tail -12 "$log"; return 1; }
 tail -1 "$log"
}
check a & pid=$!
check b
wait "$pid"
