"""Independent, paired complete-scene tilt recovery confirmation."""
import json, hashlib, random
from pathlib import Path
import numpy as np
import torch
from upright_sorter import UprightSorter, PROFILE, PROFILES, upright, ROOT, OUT, net, network, ANGLES, states, CHECKPOINT, act, load_predictions
from scripts.sorting_pick_place import Sorter
from full_tempo_ppo import OPTIONS
from yaw_ppo import network as yaw_network
SEEDS=range(981000,981012)

def main(shard):
    torch.set_num_threads(1); policy=ROOT/'model/actor.pt'; speed=OUT/'runtime_6.pt'
    summary=json.loads((ROOT/'full/ppo/summary.json').read_text())
    assert hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()==summary['checkpoint_sha256']
    assert hashlib.sha256(policy.read_bytes()).hexdigest()==summary['yaw_sha256']
    yd=torch.load(policy,map_location='cpu',weights_only=True); ya=yaw_network(3).eval(); ya.load_state_dict(yd['actor'])
    sd=torch.load(speed,map_location='cpu',weights_only=True); sa=net(4).eval();sa.load_state_dict(sd['actor'])
    assert tuple(yd['angles'])==ANGLES and list(sd['options'].items())==list(OPTIONS.items())
    @torch.no_grad()
    def yp(d,c): return ANGLES[int(ya(states([dict(detection=d.position_m,class_id=c)])).argmax())]
    env=act.make_env(device='cpu',task='sorting_shape_color'); path=OUT/f'upright_confirmation_shard{shard}.jsonl'
    try:
        pred=load_predictions(CHECKPOINT,env.device)
        with path.open('x',buffering=1) as f:
            for seed in list(SEEDS)[shard::3]:
                probe=Sorter(env,pred,seed)
                layout=probe.layout_seed
                runs={}
                assert len(probe.opening_objects)==9
                for recovery in ((False,True) if seed%2 else (True,False)):
                    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
                    s=UprightSorter(env,pred,seed,layout_seed=layout,yaw_selector=yp)
                    assert s.entity_slot==probe.entity_slot and len(s.opening_objects)==9
                    s.mode='ppo';s.actor=sa;s.decisions=[];s.events_pose=[];s.correct=recovery
                    s.direction='far';s.residual,s.open_scale=PROFILES['far']
                    r=s.run(); final=r['final']
                    assert len(final)==9 and len(s.decisions)==len(r['attempts'])
                    for d,a in zip(s.decisions,r['attempts'],strict=True):
                        assert d['entity']==a['entity_id'] and d['ok']==a['success']
                        d['retry_index']=a['retry_index']
                    upright_n=sum(v['upright_ok'] for v in final)
                    strict=bool(r['success'] and r['slot_order_ok'] and all(v['cycle_passed'] and v['placed'] and v['upright_ok'] for v in final))
                    runs['recovery' if recovery else 'baseline']=dict(success=strict,slots_ok=r["slot_order_ok"],placed=sum(v['position_ok'] and v['cycle_passed'] for v in final),upright=upright_n,steps=r['steps'],attempts=len(r['attempts']),layout=r['opening_marks']['layout_seed'],slots=r['opening_marks']['true_slots'],initial=r['initial_positions_m'],targets=[x['position_m'] for x in r['opening_marks']['targets']],max_tilt=max(v['tilt_deg'] for v in final),events=s.events_pose,decisions=s.decisions,final=final)
                a,b=runs['baseline'],runs['recovery']
                assert a['layout']==layout==b['layout'] and a['slots']==b['slots']
                assert np.allclose(a['initial'],b['initial'],atol=1e-5,rtol=0)
                assert np.allclose(a['targets'],b['targets'],atol=1e-5,rtol=0)
                row=dict(seed=seed,layout=layout,runs=runs)
                f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
                print('UPRIGHT',seed,a['success'],a['upright'],b['success'],b['upright'],b['steps'],flush=True)
    finally: env.close()
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--shard',type=int,choices=range(3),required=True);main(p.parse_args().shard)
