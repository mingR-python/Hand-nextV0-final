"""Summarize repeated frozen-layout runs and per-stage object displacement."""
from __future__ import annotations
import json, math, sys
from pathlib import Path

root=Path(sys.argv[1])
rows=json.loads((root/'summary.json').read_text(encoding='utf8'))
print(f"runs={len(rows)} success={sum(r['success'] for r in rows)} failures={sum(not r['success'] for r in rows)}")
print('steps min/median/max=', min(r['steps'] for r in rows), sorted(r['steps'] for r in rows)[len(rows)//2], max(r['steps'] for r in rows))
for f in sorted(root.glob('rep-*.json')):
    d=json.loads(f.read_text(encoding='utf8'))
    failed=[a for a in d['attempts_detail'] if not a['success']]
    if not failed: continue
    print(f"rep={d['rep']} whole_success={d['success']} failures={len(failed)}")
    for a in failed:
        samples=a['grasp_samples']
        if not samples: continue
        start=samples[0]['position_m'][:2]
        phase={}
        for x in samples:
            phase.setdefault(x['stage'],[]).append(math.dist(start,x['position_m'][:2])*1000)
        print(' entity=',a['entity_id'],'yaw=',a['yaw'],'cache=',a.get('source_from_cache'),
              'hold=',a['lift_hold_steps'],'reason=',a['reason'],
              'phase_max_mm=',{k:round(max(v),1) for k,v in phase.items()})
