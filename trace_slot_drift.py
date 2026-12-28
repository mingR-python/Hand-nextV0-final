"""Replay failed training layouts with logged requested actions. No object state edits."""
import json, random, sys
import numpy as np
import torch
from adaptive_carry_ppo import Adaptive, D, ROOT, CHECKPOINT, act, load_predictions, network, ANGLES, states, model
from dexsuite.environments.single.sorting.placement import SLOT_EXTENTS

class Trace(Adaptive):
    def attempt(self,detection,entity,place,slot,previous_failures,visible=frozenset()):
        self.active=int(entity.idx)
        self.phase='attempt'
        result=super().attempt(detection,entity,place,slot,previous_failures,visible)
        if result['success'] and detection.class_id==2:
            target=np.asarray(place[:2]).copy()
            self.watch[self.active]=(entity,target)
            self.record(entity,target,'accepted')
        return result

    def execute(self,planned,*args,**kwargs):
        if planned and planned[0][0].stage=='抬高避障':
            if len(self.batch)>=len(self.requests): raise RuntimeError('different delivery count')
            self.strategy=str(self.requests[len(self.batch)])
        return super().execute(planned,*args,**kwargs)

    def set_stage(self,stage,*args): self.phase=stage
    def record(self,e,target,kind):
        err=e.get_pos().flatten().cpu().numpy()[:2]-target
        self.trace.append(dict(step=self.steps,active=self.active,watched=int(e.idx),phase=self.phase,kind=kind,mm=(err*1000).tolist()))
    def frame(self,repeat=1):
        if repeat!=1:return
        for idx,(e,target) in list(self.watch.items()):
            err=e.get_pos().flatten().cpu().numpy()[:2]-target
            if np.any(abs(err)>SLOT_EXTENTS):
                self.record(e,target,'first_exit');del self.watch[idx]


def main(shard):
    torch.set_num_threads(1);torch.manual_seed(1729)
    yaw=network(3).eval();yaw.load_state_dict(torch.load(ROOT/'model/actor.pt',weights_only=True,map_location='cpu')['actor'])
    actor=model(4).eval();actor.load_state_dict(torch.load(D/'actor_64.pt',weights_only=True,map_location='cpu')['actor'])
    def select(d,c):return ANGLES[int(yaw(states([dict(detection=d.position_m,class_id=c)])).argmax())]
    failed=[r for r in map(json.loads,(D/'train.jsonl').read_text().splitlines()) if not r['ok']]
    env=act.make_env(device='cpu',task='sorting_shape_color')
    try:
        pred=load_predictions(CHECKPOINT,env.device)
        for row in failed[shard::2]:
            seed=row['seed'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
            s=Trace(env,pred,seed,layout_seed=row['layout'],yaw_selector=select)
            s.mode='approach';s.policy=actor;s.strategy='3';s.batch=[];s.correct=True
            s.requests=[d['action'] for d in row['choices']];s.trace=[];s.watch={};s.capture=s;s.phase='start';s.active=None
            try:r=s.run()
            except RuntimeError as ex:
                if str(ex)!='different delivery count':raise
                print(seed,'diverged',s.trace);continue
            match=[(d['entity'],d['action'],d['ok'],d['steps']) for d in s.batch]==[(d['entity'],d['action'],d['ok'],d['steps']) for d in row['choices']] and s.steps==row['steps']
            out=dict(seed=seed,matched=match,slot_order_ok=r['slot_order_ok'],true_slots=r['opening_marks']['true_slots'],trace=s.trace,final=r['final'])
            act.write_json(D/f'drift_{seed}.json',out)
            print('DRIFT',seed,match,r['slot_order_ok'],s.trace,flush=True)
    finally:env.close()
if __name__=='__main__':main(int(sys.argv[1]))
