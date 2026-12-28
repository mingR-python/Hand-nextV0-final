"""Frozen-yaw 60-layout paired holdout: baseline timing vs 10% faster approach+carry."""
from __future__ import annotations
import hashlib, json, math, random
from pathlib import Path
from statistics import mean
import numpy as np
import torch
from scripts.sorting_pick_place import Sorter, CHECKPOINT, Command, PHASES, act, load_predictions
from yaw_ppo import network, ANGLES
from paired_yaw_ppo import states

ROOT=Path('outputs/paired_yaw_v1')
OPTIONS={'baseline':(), 'fast_approach_carry':(PHASES[0], '搬运到分类区')}

def retime(commands, stages):
    out=[]
    for stage, group in __import__('itertools').groupby(commands,key=lambda c:c.stage):
        block=list(group)
        if stage not in stages:
            out.extend(block); continue
        n=max(2,round(len(block)*.9))
        # Preserve endpoints and interpolate all interior points across the original trajectory.
        for i in range(n):
            pos=i*(len(block)-1)/(n-1); lo=int(pos); hi=min(lo+1,len(block)-1); f=pos-lo
            a,b=block[lo],block[hi]
            out.append(Command(stage,a.wrist.lerp(b.wrist,f),a.fingers.lerp(b.fingers,f),
                               optional=a.optional and b.optional))
    return out

class TempoSorter(Sorter):
    stages=()
    def grasp_commands(self,*args,**kwargs):
        commands,offset=super().grasp_commands(*args,**kwargs)
        return retime(commands,self.stages),offset
    def place_commands(self,*args,**kwargs):
        return retime(super().place_commands(*args,**kwargs),self.stages)

def joint_pos(obs):
    return torch.cat([obs['state'][k]['qpos'].flatten() for k in ('manipulator','gripper')]).clone()

def run(sorter):
    env=sorter.env; original=env.step; prev=joint_pos(sorter.obs); travel=torch.zeros_like(prev); peak=0.;count=0
    def wrapped(*args,**kwargs):
        nonlocal prev,travel,peak,count
        result=original(*args,**kwargs); now=joint_pos(result[0]);dq=(now-prev).abs()
        travel+=dq; peak=max(peak,20*float(dq.max()));prev=now;count+=1;return result
    env.step=wrapped
    try: result=sorter.run()
    finally: env.step=original
    if count!=result['steps'] or travel.numel()!=23:raise RuntimeError((count,result['steps'],travel.shape))
    opening=result['opening_marks'];placed=sum(x['placed'] and x['cycle_passed'] for x in result['final'])
    return dict(success=bool(result['success'] and result['slot_order_ok'] and placed==9),slots_ok=bool(result['slot_order_ok']),placed=placed,
      steps=count,attempts=len(result['attempts']),arm_rad=float(travel[:7].sum()),hand_rad=float(travel[7:].sum()),
      joint_l1_rad=float(travel.sum()),joint_sq_proxy=float(travel.square().sum()),peak_interval_rad_s=peak,
      layout=int(opening['layout_seed']),slots=list(opening['true_slots']),initial=result['initial_positions_m'],
      targets=[x['position_m'] for x in opening['targets']], yaws=[x.get('wrist_yaw_deg') for x in result['attempts']])

def exact_p(w,l):
 n=w+l
 return 1. if not n else min(1.,2*sum(math.comb(n,k) for k in range(min(w,l)+1))/2**n)

def main():
 torch.set_num_threads(1); actor_path=ROOT/'model/actor.pt';ref=json.loads((ROOT/'full/ppo/summary.json').read_text())
 for path,key in ((CHECKPOINT,'checkpoint_sha256'),(actor_path,'yaw_sha256')):
  if hashlib.sha256(path.read_bytes()).hexdigest()!=ref[key]:raise ValueError(f'Frozen model changed: {path}')
 payload=torch.load(actor_path,weights_only=True,map_location='cpu');assert tuple(payload['angles'])==ANGLES
 actor=network(len(ANGLES)).eval();actor.load_state_dict(payload['actor'])
 @torch.no_grad()
 def yaw(det,cls):
  x=states([dict(detection=det.position_m,class_id=cls)])
  return ANGLES[int(actor(x).argmax())]
 out=ROOT/'tempo_screen/holdout60';out.mkdir(parents=True,exist_ok=False)
 env=act.make_env(device='cpu',task='sorting_shape_color'); rows=[]
 try:
  preds=load_predictions(CHECKPOINT,env.device)
  with (out/'rows.jsonl').open('x',buffering=1) as log:
   for i,seed in enumerate(range(931000,931060)):
    opening=Sorter(env,preds,seed)
    if len(opening.opening_objects)!=9:raise ValueError((seed,'not nine objects'))
    order=list(OPTIONS);random.Random(seed*7919+17).shuffle(order);runs={}
    fingerprints={}
    for name in order:
     random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
     sorter=TempoSorter(env,preds,seed,layout_seed=opening.layout_seed,yaw_selector=yaw)
     if len(sorter.opening_objects)!=9 or sorter.entity_slot!=opening.entity_slot:raise ValueError((seed,name,'opening mismatch'))
     fingerprints[name]=(sorter.layout_seed,list(env.object_slots),sorter.initial_positions if hasattr(sorter,'initial_positions') else [x.get_pos().cpu().tolist() for x in env.objects])
     sorter.stages=OPTIONS[name];runs[name]=run(sorter)
     print(seed,name,runs[name]['success'],runs[name]['steps'],runs[name]['attempts'],flush=True)
    b,f=runs['baseline'],runs['fast_approach_carry']
    if fingerprints['baseline'][0]!=fingerprints['fast_approach_carry'][0] or fingerprints['baseline'][1]!=fingerprints['fast_approach_carry'][1] or not np.allclose(fingerprints['baseline'][2],fingerprints['fast_approach_carry'][2],atol=1e-5,rtol=0):raise ValueError((seed,'pair mismatch'))
    row=dict(seed=seed,layout_seed=int(opening.layout_seed),runs=runs)
    print(json.dumps(row,allow_nan=False),file=log);rows.append(row)
    if (i+1)%10==0:print(f'PROGRESS {i+1}/60',flush=True)
 finally:env.close()
 b=[r['runs']['baseline'] for r in rows];f=[r['runs']['fast_approach_carry'] for r in rows]
 w=sum(y['success'] and not x['success'] for x,y in zip(b,f));l=sum(x['success'] and not y['success'] for x,y in zip(b,f));shared=[(x,y) for x,y in zip(b,f) if x['success'] and y['success']]
 report={'n':60,'success':{'baseline':sum(x['success'] for x in b),'fast':sum(x['success'] for x in f)},
   'paired_success':{'win':w,'loss':l,'tie':60-w-l,'p_exact_two_sided':exact_p(w,l)},
   'metrics':{},'shared_success_n':len(shared),'shared_success_metrics':{}}
 for key in ('steps','attempts','arm_rad','hand_rad','joint_l1_rad','joint_sq_proxy','peak_interval_rad_s'):
  diffs=[y[key]-x[key] for x,y in zip(b,f)]
  report['metrics'][key]={'baseline_mean':mean(x[key] for x in b),'fast_mean':mean(y[key] for y in f),'mean_delta_fast_minus_baseline':mean(diffs)}
  sd=[y[key]-x[key] for x,y in shared]
  report['shared_success_metrics'][key]={'baseline_mean':mean(x[key] for x,y in shared) if shared else None,'fast_mean':mean(y[key] for x,y in shared) if shared else None,'mean_delta_fast_minus_baseline':mean(sd) if sd else None}
 act.write_json(out/'summary.json',report);print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
