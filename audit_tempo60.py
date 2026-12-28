"""Validate complete tempo pairs and bootstrap differences by layout, not object."""
import json
from pathlib import Path
import numpy as np

root = Path('outputs/paired_yaw_v1/tempo_screen')
folder = root/'holdout60'


def read_rows(path):
    return [json.loads(line) for line in (path/'rows.jsonl').read_text(encoding='utf8').splitlines()]


def audit(rows):
    if len(rows)!=60 or {r['seed'] for r in rows}!=set(range(931000,931060)):
        raise ValueError('Missing, duplicate or unexpected seeds')
    layouts = {r['layout_seed'] for r in rows}
    if len(layouts)!=60 or layouts.intersection(r['runs']['baseline']['layout'] for r in read_rows(root/'full_v2')):
        raise ValueError('Repeated layout or overlap with pilot')
    pairs = []
    for r in rows:
        a,b = (r['runs'][key] for key in ('baseline','fast_approach_carry'))
        if a['layout']!=r['layout_seed'] or b['layout']!=a['layout'] or a['slots']!=b['slots'] or len(a['slots'])!=9:
            raise ValueError((r['seed'],'layout/slots'))
        for k in ('initial','targets'):
            if len(a[k])!=9 or not np.allclose(a[k],b[k],rtol=0,atol=1e-5):
                raise ValueError((r['seed'],k))
        for t in (a,b):
            if t['success'] and (not t['slots_ok'] or t['placed']!=9):
                raise ValueError((r['seed'],'terminal'))
        pairs.append((a,b))
    return pairs


def stats(pairs):
    if not pairs:
        return None
    report={'n':len(pairs)}
    idx=np.random.default_rng(31).integers(len(pairs),size=(10000,len(pairs)))
    for k in ('success','slots_ok','placed','steps','attempts','arm_rad','hand_rad','joint_l1_rad','peak_interval_rad_s'):
        a,b=np.array([[x[k],y[k]] for x,y in pairs],dtype=float).T
        delta=b-a
        report[k]=dict(original=a.mean(),fast=b.mean(),delta=delta.mean(),
                       ci95=np.quantile(delta[idx].mean(axis=1),[.025,.975]).tolist(),
                       lower=int((delta<0).sum()),higher=int((delta>0).sum()))
    return report


if __name__=='__main__':
    pairs=audit(read_rows(folder))
    shared=[(a,b) for a,b in pairs if a['success'] and b['success']]
    same=[(a,b) for a,b in shared if a['attempts']==b['attempts']]
    result=dict(all_pairs=stats(pairs),both_success=stats(shared),both_success_equal_attempts=stats(same))
    with (folder/'paired_metrics.json').open('x',encoding='utf8') as f:
        json.dump(result,f,allow_nan=False,indent=2)
    print(result['all_pairs']['steps'])
