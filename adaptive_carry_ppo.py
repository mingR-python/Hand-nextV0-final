"""Post-lift PPO development only. Privileged Genesis feedback shared by fixed controls."""
import hashlib, json, random, time
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from torch.distributions import Categorical
from upright_sorter import UprightSorter, upright
from full_tempo_ppo import ROOT, OUT, CHECKPOINT, act, load_predictions, network, ANGLES, states
from scripts.sorting_pick_place import Sorter, grasp_contacts
from probe_tempo_holdout import retime
from yaw_ppo import update

D=ROOT/'adaptive_carry_v3'
STAGE='搬运到分类区'
# Multiple endpoint-preserving 0.9 resamplings: 100%, 90%, ~73%, ~59%.
LEVELS=(0,1,3,5)
TRAIN=range(1050000,1050064)
DEV=range(1060000,1060012)

def model(n):
    return torch.nn.Sequential(torch.nn.Linear(12,48),torch.nn.Tanh(),torch.nn.Linear(48,n))

class Adaptive(UprightSorter):
    def attempt(self,detection,entity,place,slot,previous_failures,visible=frozenset()):
        self.retry=previous_failures
        self.observation=None
        self.choice=None
        result=super().attempt(detection,entity,place,slot,previous_failures,visible)
        if self.choice is not None:
            row=self.choice
            row.update(ok=bool(result['success']),steps=self.steps-row.pop('start'),entity=int(entity.idx))
            self.batch.append(row)
        return result

    def execute(self,planned,class_id,slot,*,entity=None,color_id=None):
        def execute(block):
            return super(Adaptive,self).execute(block,class_id,slot,entity=entity,color_id=color_id)
        if entity is None or not planned: return execute(planned)
        if planned[0][0].stage!='抬高避障':
            samples=execute(planned)
            if len(samples)>=10 and samples[-1]['stage']=='保持':
                xyz=np.array([s['position_m'] for s in samples[-10:]])
                self.observation=float(np.linalg.norm(xyz[-1]-xyz[0]))
            return samples
        pos=entity.get_pos().flatten().cpu().numpy()
        delta=np.asarray(self.slot_centers[class_id][slot])[:2]-pos[:2]
        bits=grasp_contacts(self.env.robot.hand_ent,entity)
        state=[float(np.linalg.norm(delta)),*map(float,delta),*[float(class_id==i) for i in range(3)],
               min(self.retry,3)/3,upright(entity,class_id)[0]/90,min(1.,(self.observation or 0.)*500),
               min(1.,float(entity.get_vel().norm())*10),bits.bit_count()/4,float(pos[2])*10]
        x=torch.tensor(state,dtype=torch.float32)
        with torch.no_grad():
            dist=Categorical(logits=self.policy(x))
            a=dist.sample() if self.strategy=='train' else dist.logits.argmax() if self.strategy=='ppo' else torch.tensor(int(self.strategy))
            idx=int(a)
        commands=[c for c,_ in planned]
        for _ in range(LEVELS[idx]): commands=retime(commands,(STAGE,))
        # All modes use the same IK check and fallback. Only the transit phase changes.
        new=self.plan(commands,self.arm.get_qpos().flatten())
        self.choice=dict(state=state,action=idx,logp=dist.log_prob(a).item(),start=self.steps,fallback=new is None)
        return execute(planned if new is None else new)

def main():
    torch.set_num_threads(1);torch.manual_seed(1729)
    ref=json.loads((ROOT/'full/ppo/summary.json').read_text());yp=ROOT/'model/actor.pt'
    for f,k in [(yp,'yaw_sha256'),(CHECKPOINT,'checkpoint_sha256')]:
        assert hashlib.sha256(f.read_bytes()).hexdigest()==ref[k]
    payload=torch.load(yp,map_location='cpu',weights_only=True); assert tuple(payload['angles'])==ANGLES
    yaw=network(3).eval();yaw.load_state_dict(payload['actor'])
    @torch.no_grad()
    def select(d,c):return ANGLES[int(yaw(states([dict(detection=d.position_m,class_id=c)])).argmax())]
    actor,critic=model(4),model(1)
    opt=torch.optim.Adam([*actor.parameters(),*critic.parameters()],lr=.003)
    D.mkdir(exist_ok=False)
    act.write_json(D/'design.json',dict(train=list(TRAIN),dev=list(DEV),levels=LEVELS,approach='fixed 90%',success='nine stable placements, slot order and tilt <=10 degrees',status='development, not confirmatory'))
    seen=set(json.loads((OUT/'layouts.json').read_text()).values())
    for f in (OUT/'confirmation60').glob('shard*.jsonl'):seen.update(json.loads(x)['layout'] for x in f.read_text().splitlines())
    env=act.make_env(device='cpu',task='sorting_shape_color')
    try:
        pred=load_predictions(CHECKPOINT,env.device)
        def opening(seed):
            probe=Sorter(env,pred,seed)
            assert len(probe.opening_objects)==9 and probe.layout_seed not in seen
            seen.add(probe.layout_seed);return probe
        def episode(seed,probe,strategy):
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
            s=Adaptive(env,pred,seed,layout_seed=probe.layout_seed,yaw_selector=select)
            assert s.entity_slot==probe.entity_slot and len(s.opening_objects)==9
            np.testing.assert_allclose(s.initial_positions,probe.initial_positions,atol=1e-5,rtol=0)
            s.mode='approach';s.policy=actor;s.strategy=strategy;s.batch=[];s.correct=True
            start=time.perf_counter();r=s.run();elapsed=time.perf_counter()-start
            assert len(r['final'])==9 and len(s.decisions)==len(r['attempts'])
            ok=bool(r['success'] and r['slot_order_ok'] and all(v['cycle_passed'] and v['position_ok'] and v['upright_ok'] for v in r['final']))
            return dict(seed=seed,layout=probe.layout_seed,strategy=strategy,ok=ok,elapsed=elapsed,steps=s.steps,attempts=len(s.decisions),choices=s.batch,final=r['final'],slots=r['opening_marks']['true_slots'],targets=[t['position_m'] for t in r['opening_marks']['targets']])
        with (D/'train.jsonl').open('x',buffering=1) as log:
            batch=[]
            for i,seed in enumerate(TRAIN,1):
                r=episode(seed,opening(seed),'train'); rows=r['choices']
                for d in rows:
                    # Remove nominal distance cost; penalize failed delivery and full-scene failure.
                    d['reward']=(178+d['state'][0]/.006-d['steps'])/40-6*int(not d['ok'])-2*int(not r['ok'])-int(d['fallback'])
                batch.extend(rows);print(json.dumps(r,allow_nan=False),file=log)
                if i%4==0:
                    assert len(batch)>1
                    def col(k,dtype=torch.float32):return torch.tensor([d[k] for d in batch],dtype=dtype)
                    change=update(actor,critic,opt,col('state'),col('action',torch.long),col('logp'),col('reward'))
                    assert change>0
                    torch.save(dict(actor=actor.state_dict(),levels=LEVELS),D/f'actor_{i}.pt')
                    print('UPDATE',i,Counter(d['action'] for d in batch),change,flush=True);batch=[]
        actor.eval().requires_grad_(False)
        with (D/'dev.jsonl').open('x',buffering=1) as log:
            for seed in DEV:
                probe=opening(seed);order=['ppo','0','1','2','3'];random.Random(seed).shuffle(order)
                runs={m:episode(seed,probe,m) for m in order}
                for r in runs.values():
                    assert r['slots']==runs['ppo']['slots']
                    np.testing.assert_allclose(r['targets'],runs['ppo']['targets'],atol=1e-5,rtol=0)
                print(json.dumps(runs,allow_nan=False),file=log)
                print('DEV',seed,{m:(r['ok'],r['steps']) for m,r in runs.items()},flush=True)
    finally:env.close()
if __name__=='__main__':main()
