set -eu
source ~/dexsuite-env/bin/activate
export LD_LIBRARY_PATH=/usr/lib/wsl/lib PYTHONPATH=.:/home/zhong/il_probe_dir OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m py_compile adaptive_carry_ppo.py
python -c 'import adaptive_carry_ppo as a; assert a.model(4)(a.torch.zeros(12)).shape==(4,);print("actor OK")'
while pgrep -f '^python -u confirm_upright.py' >/dev/null; do sleep 10; done
sha256sum -c outputs/paired_yaw_v1/runtime_pilot_v2/confirmation60/frozen.sha256
log=outputs/paired_yaw_v1/adaptive_carry_v3.log
python -u adaptive_carry_ppo.py > "$log" 2>&1 || { tail -20 "$log"; exit 1; }
tail -1 "$log"
