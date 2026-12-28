set -eu
source ~/dexsuite-env/bin/activate
export LD_LIBRARY_PATH=/usr/lib/wsl/lib PYTHONPATH=.:/home/zhong/il_probe_dir OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
D=outputs/paired_yaw_v1/runtime_pilot_v2
python -m py_compile confirm_upright.py upright_sorter.py evaluate_runtime_holdout.py
python confirm_upright.py --help
while pgrep -f '^python -u evaluate_runtime_holdout.py shard' >/dev/null; do sleep 15; done
sha256sum -c "$D/confirmation60/frozen.sha256"
run(){ python -u confirm_upright.py --shard "$1" > "$D/upright_confirm_$1.log" 2>&1 || { tail -10 "$D/upright_confirm_$1.log"; return 1; }; }
run 0 & a=$!
run 1 & b=$!
run 2 & c=$!
rc=0
for pid in "$a" "$b" "$c"; do wait "$pid" || rc=1; done
[ "$rc" = 0 ] || exit 1
python - <<'PY'
import json, pathlib
from scipy.stats import binomtest
out=pathlib.Path('outputs/paired_yaw_v1/runtime_pilot_v2')
rows=[json.loads(x) for i in range(3) for x in (out/f'upright_confirmation_shard{i}.jsonl').read_text().splitlines()]
assert len(rows)==len({r['layout'] for r in rows})==12 and {r['seed'] for r in rows}==set(range(981000,981012))
prior={json.loads(x)['layout'] for f in (out/'confirmation60').glob('shard*.jsonl') for x in f.read_text().splitlines()}
prior.update(json.loads(x)['run']['layout'] for x in (out/'train.jsonl').read_text().splitlines())
prior.update(json.loads((out/'layouts.json').read_text()).values())
assert not prior.intersection(r['layout'] for r in rows)
pairs=[(r['runs']['baseline'],r['runs']['recovery']) for r in rows]
w=sum(b['success'] and not a['success'] for a,b in pairs); l=sum(a['success'] and not b['success'] for a,b in pairs)
report=dict(n=12,wins=w,losses=l,p=binomtest(w,w+l).pvalue if w+l else 1)
for m in ('baseline','recovery'):
 runs=[r['runs'][m] for r in rows]; fallen=[]
 for r in runs:
  for v in r['final']:
   if v['class_id']!=2:continue
   first=next((d for d in r['decisions'] if d['entity']==v['entity_id']),None)
   if first and first['initial_tilt']>=60: fallen.append(bool(v['cycle_passed'] and v['position_ok'] and v['upright_ok']))
 report[m]=dict(success=sum(r['success'] for r in runs),fallen_at_first_attempt=len(fallen),fallen_final_ok=sum(fallen),mean_steps=sum(r['steps'] for r in runs)/12)
(out/'upright_confirmation_summary.json').write_text(json.dumps(report,indent=2));print(report)
PY
