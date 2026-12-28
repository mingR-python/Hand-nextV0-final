import json, sys
from pathlib import Path
import numpy as np

root = Path(sys.argv[1])
modes = ('bc','rule','next')
def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def same(a,b):
    if isinstance(a,dict):
        return isinstance(b,dict) and a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    return np.allclose(a,b,rtol=0,atol=1e-5)

config = [read(root/m/'summary.json') for m in modes]
for key in ('checkpoint_sha256','control_hz','device','seeds','layout_seeds'):
    if any(c[key]!=config[0][key] for c in config): raise ValueError(key)
report = {}
for seed in config[0]['seeds']:
    rows = [read(root/m/f'seed-{seed}.json') for m in modes]
    for r in rows:
        opening = r['opening_marks']
        if opening['layout_seed'] != config[0]['layout_seeds'][str(seed)] or len(opening['layout_samples']) != 1:
            raise ValueError(f'unexpected layout {seed}')
        if len(r['initial_positions_m'])!=9 or len(opening['targets'])!=9 or opening['true_slots']!=rows[0]['opening_marks']['true_slots'] or opening['targets']!=rows[0]['opening_marks']['targets']:
            raise ValueError(f'slot mismatch {seed}')
    for r in rows[1:]:
        if rows[0]['opening_marks']['layout_seed'] != r['opening_marks']['layout_seed'] or not all(same(rows[0][k],r[k]) for k in ('initial_positions_m','target_centers_visual_m')):
            raise ValueError(f'unmatched layout {seed}')
    report[seed] = {}
    for mode,r in zip(modes,rows):
        attempts = r['attempts']
        placed = sum(x['cycle_passed'] and x['placed'] for x in r['final'])
        passed = bool(r['success'] and placed==9 and r['slot_order_ok'])
        stale = sum(a['source_from_cache'] and a['retry_index']>0 for a in attempts)
        if mode!='bc' and stale: raise ValueError('cached retry')
        report[seed][mode]=dict(opening=len(r["opening_marks"]["objects"]),order=r["slot_order_ok"],passed=passed, placed=placed, steps=r['steps'], attempts=len(attempts), stale=stale,
                                retries=[a.get('wrist_yaw_deg') for a in attempts if a['retry_index']],blocks=len(r['events']))
    print(seed,report[seed])
for m in modes:
    print(m,{k:sum(row[m][k] for row in report.values()) for k in ('passed','placed','attempts','steps','stale','blocks')})
(root/'paired.json').write_text(json.dumps(report,indent=2))
