"""Matched single-grasp yaw screen. Repeat zero to estimate simulation noise."""
import argparse, json, random
from pathlib import Path
import torch
import numpy as np
from .residual_grasp_env import ResidualGraspEnv


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--episodes',type=int,default=60)
    p.add_argument('--output',type=Path,default=Path('outputs/candidates'))
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    env=ResidualGraspEnv(device='cpu')
    results=[]
    try:
        with (args.output/'rows.jsonl').open('x',buffering=1) as log:
            for i in range(args.episodes):
                seed=380000+i
                trials={}
                order=[('base',0),('minus',-35),('plus',35),('repeat',0)]
                random.Random(seed).shuffle(order)
                for name,yaw in order:
                    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
                    env.episode_count=i%3
                    env.yaw_deg=yaw
                    env.reset(seed=seed)
                    start=[o.get_pos().cpu().flatten().tolist() for o in env.env.objects]
                    key=[int(env.entity.idx),env.class_id,int(env.env.object_slots[env.entity.idx//3]),*map(float,env.entity.get_pos().cpu().tolist()),*map(float,env.detection.position_m)]
                    if not trials:
                        ref,identity=start,key
                    if key!=identity or not np.allclose(ref,start,rtol=0,atol=1e-5):
                        raise ValueError(f'layout or object mismatch {seed} {name}')
                    while True:
                        _,_,done,timeout,info=env.step(np.zeros(22,dtype=np.float32))
                        if done or timeout: break
                    trials[name]=bool(info['success'])
                row=dict(seed=seed,identity=identity,positions=ref,**trials)
                print(json.dumps(row,allow_nan=False),file=log)
                results.append(row)
    finally:
        env.close()
    stats={k:sum(r[k] for r in results) for k in trials}
    stats.update(n=len(results),mixed=sum(len({r['base'],r['minus'],r['plus']})>1 for r in results),
                 all_pass=sum(r['base'] and r['minus'] and r['plus'] for r in results),
                 all_fail=sum(not (r['base'] or r['minus'] or r['plus']) for r in results),
                 repeat_disagree=sum(r['base']!=r['repeat'] for r in results),
                 rescue=sum(not(r['base'] or r['repeat']) and (r['plus'] or r['minus']) for r in results),
                 paired={name:{'win':sum((not r['base']) and r[name] for r in results),
                               'loss':sum(r['base'] and (not r[name]) for r in results),
                               'tie':sum(r['base']==r[name] for r in results)} for name in ('minus','plus')})
    print(stats)
    (args.output/'summary.json').write_text(json.dumps(stats,indent=2))

if __name__=='__main__': main()
