"""One-decision PPO over safe phase-timing candidates, rewarded by simulated actuator work."""
from __future__ import annotations
import argparse,json,random,time
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.distributions import Categorical
from scripts import train_sorting_act as act
from scripts.reinforcement_learning.skrl.time_scaled_env import TimeScaledGraspEnv
from yaw_ppo import update

OPTIONS={'baseline':(0,0,0,0,0),'approach':(.1,0,0,0,0),'carry':(0,0,0,.1,0),'both':(.1,0,0,.1,0)}

def net(out,device):return nn.Sequential(nn.Linear(8,32),nn.Tanh(),nn.Linear(32,out)).to(device)
def state(env,cls):
 xy=np.asarray(env.detection.position_m[:2]); off=[np.subtract(d.position_m[:2],xy) for d in env.visible_detections if d is not env.detection and d.position_m is not None];near=min(off,key=np.linalg.norm) if off else np.zeros(2)
 return [float(xy[0]-.4)*5,float(xy[1])*3,*np.eye(3)[cls].tolist(),*np.clip(near*5,-2,2).tolist(),len(off)/8]
def joints(env):
 return torch.cat([env.env.robot.arm_ent.get_dofs_position().flatten(),env.env.robot.hand_ent.get_dofs_position().flatten()]).clone()
def rollout(env,seed,cls,actor,device,mode):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);env.episode_count=cls;env.reset(seed=seed)
 x=state(env,cls);dist=Categorical(logits=actor(torch.tensor(x,dtype=torch.float32,device=device)))
 a=dist.sample() if mode=='train' else dist.probs.argmax();logp=dist.log_prob(a).item();option=list(OPTIONS)[int(a)]
 action=np.asarray(OPTIONS[option],dtype=np.float32); env._apply_time_scale(action)
 prev=joints(env);travel=torch.zeros_like(prev);work=0.;steps=0;ik=0
 original=env.env.step
 def wrapped(*args,**kwargs):
  nonlocal prev,travel,work,steps
  obs,reward,term,trunc,info=original(*args,**kwargs);now=joints(env);travel+=(now-prev).abs();prev=now
  for ent in (env.env.robot.arm_ent,env.env.robot.hand_ent):
   tau=ent.get_dofs_control_force();vel=ent.get_dofs_velocity();work+=float((tau.abs()*vel.abs()).sum())*env.env.sim_dt
  steps+=1;return obs,reward,term,trunc,info
 env.env.step=wrapped
 try:
  done=False;info={}
  while not done:
   _,_,term,trunc,info=env.step(action);ik+=int(not info.get('ik_ok',True));done=bool(term) or bool(trunc)
 finally:env.env.step=original
 success=bool(info.get('success')); work=float(work)
 # Success dominates; among successes prefer lower work and time. Failed fast rollouts are strongly negative.
 reward=(100. if success else -100.) - .002*work - .02*steps - .5*ik
 return dict(seed=seed,cls=cls,state=x,action=int(a),option=option,logp=logp,success=success,reward=reward,steps=steps,work_abs_j=work,arm_rad=float(travel[:7].sum()),hand_rad=float(travel[7:].sum()),ik=ik)

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--updates',type=int,default=12);p.add_argument('--batch',type=int,default=32);p.add_argument('--pairs',type=int,default=120);p.add_argument('--device',default='cuda');a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=False);dev=a.device
 actor,critic=net(4,dev),net(1,dev);torch.manual_seed(77);nn.init.zeros_(actor[-1].weight);nn.init.zeros_(actor[-1].bias);actor[-1].bias.data[0]=.5;opt=torch.optim.Adam([*actor.parameters(),*critic.parameters()],lr=.003)
 env=TimeScaledGraspEnv(device='cpu')
 try:
  with (a.out/'train.jsonl').open('x',buffering=1) as log:
   for u in range(a.updates):
    rows=[]
    for i in range(a.batch):
     r=rollout(env,940000+u*a.batch+i,i%3,actor,dev,'train');rows.append(r);print(json.dumps(r),file=log)
    def b(k,dtype=torch.float32):return torch.tensor([r[k] for r in rows],device=dev,dtype=dtype)
    change=update(actor,critic,opt,b('state'),b('action',torch.long),b('logp'),b('reward'))
    print('update',u+1,'success',sum(r['success'] for r in rows),'mean_work',np.mean([r['work_abs_j'] for r in rows]),'choices',{k:sum(r['option']==k for r in rows) for k in OPTIONS},'delta',change,flush=True)
    torch.save({'actor':actor.state_dict(),'options':OPTIONS,'seed':77},a.out/f'tempo_energy_{u+1}.pt')
  actor.eval();pairs=[]
  with (a.out/'pairs.jsonl').open('x',buffering=1) as log:
   for i in range(a.pairs):
    group={m:rollout(env,950000+i,i%3,actor,dev,m) for m in ('ppo','baseline','approach','carry','both')};base=group['baseline'];ok=all(np.allclose(group[m]['state'],base['state']) and group[m]['cls']==base['cls'] for m in group)
    if ok:pairs.append(group);print(json.dumps({'matched':ok,'runs':group},allow_nan=False),file=log)
  report={'matched':len(pairs),'policies':{m:{'success':sum(g[m]['success'] for g in pairs),'mean_steps':float(np.mean([g[m]['steps'] for g in pairs])),'mean_work_abs_j':float(np.mean([g[m]['work_abs_j'] for g in pairs])),'mean_reward':float(np.mean([g[m]['reward'] for g in pairs]))} for m in ('ppo','baseline','approach','carry','both')}}
  (a.out/'summary.json').write_text(json.dumps(report,indent=2));print(report)
 finally:env.close()
if __name__=='__main__':main()
