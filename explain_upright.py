from pathlib import Path
import json, math
from collections import Counter
from scipy.stats import binomtest
P=Path('outputs/paired_yaw_v1/runtime_pilot_v2')
files=list(P.glob('upright_confirmation_shard*.jsonl'))
if len(files)!=3: raise SystemExit(f'expected 3 shards, got {len(files)}')
rows=[json.loads(x) for f in files for x in f.read_text(encoding='utf8').splitlines()]
if len(rows)!=12 or {r['seed'] for r in rows}!=set(range(981000,981012)): raise SystemExit('incomplete pairs')
if len({r['layout'] for r in rows})!=12: raise SystemExit('duplicate layout')
prev={json.loads(x)['layout'] for f in (P/'confirmation60').glob('shard*.jsonl') for x in f.read_text().splitlines()}
prev|={json.loads(x)['run']['layout'] for x in (P/'train.jsonl').read_text().splitlines()}
prev|=set(json.loads((P/'layouts.json').read_text()).values())
prev|=set(json.loads((Path('outputs/paired_yaw_v1/holdout120/layouts.json')).read_text()).values())
assert not prev.intersection(r['layout'] for r in rows)
paired=[];fallen=Counter();details=[]
for row in rows:
 a,b=row['runs']['baseline'],row['runs']['recovery'];paired.append((a,b))
 for mode,r in [('baseline',a),('recovery',b)]:
  start=next((x for x in r['decisions'] if x['entity']==12),None)
  end=next(x for x in r['final'] if x['entity_id']==12)
  if start and start.get('initial_tilt',0)>=60:
   fallen[mode+' n']+=1
   fallen[mode+' upright placed']+=bool(end['cycle_passed'] and end['position_ok'] and end['upright_ok'])
   details.append((row['seed'],mode,round(start['initial_tilt']),round(end['tilt_deg'],1),end.get('error_mm'),len([x for x in r['decisions'] if x['entity']==12])))
w=sum(b['success'] and not a['success'] for a,b in paired);l=sum(a['success'] and not b['success'] for a,b in paired)
print('paired recovery wins/losses',w,l,'exact p',binomtest(w,w+l).pvalue if w+l else 1)
for m in ('baseline','recovery'):
 rs=[r['runs'][m] for r in rows]
 print(m,'strict successes',sum(x['success'] for x in rs),'9 upright',sum(x['upright']==9 for x in rs),'mean steps',sum(x['steps'] for x in rs)/len(rs),'mean attempts',sum(x['attempts'] for x in rs)/len(rs),'fallen-cyl',fallen[m+' upright placed'],'/',fallen[m+' n'])
print('cylinder cases',details)
(Path(P/'upright_confirmation_summary.json')).write_text(json.dumps({'n':12,'wins':w,'losses':l,'p':binomtest(w,w+l).pvalue if w+l else 1,'baseline_strict':sum(r['runs']['baseline']['success'] for r in rows),'recovery_strict':sum(r['runs']['recovery']['success'] for r in rows),'fallen_cylinders':details},indent=2))
