"""Blind paired full-scene evaluation for timing PPO vs frozen timing rules."""
import argparse, hashlib, json, math, random, time
from pathlib import Path
import numpy as np
import torch
from scipy.stats import binomtest
from full_tempo_ppo import ROOT, OUT, MODES, RuntimeSorter, net, OPTIONS
from paired_yaw_ppo import states
from scripts.sorting_pick_place import CHECKPOINT, Sorter, act, load_predictions
from yaw_ppo import ANGLES, network

SEEDS=range(982000,982060)
COMPARATORS=('baseline','approach','carry','both')
ALL=(*COMPARATORS,'ppo')

def run_shard(shard):
    torch.set_num_threads(1)
    dest=OUT/'confirmation60'
    dest.mkdir(exist_ok=True)
    policy=ROOT/'model/actor.pt'; speed=OUT/'runtime_6.pt'
    ref=json.loads((ROOT/'full/ppo/summary.json').read_text())
    for path,key in ((CHECKPOINT,'checkpoint_sha256'),(policy,'yaw_sha256')):
        if hashlib.sha256(path.read_bytes()).hexdigest()!=ref[key]:
            raise ValueError(f'frozen checkpoint hash mismatch: {path}')
    yaw_data=torch.load(policy,weights_only=True,map_location='cpu')
    if tuple(yaw_data['angles'])!=ANGLES: raise ValueError('yaw action mismatch')
    yaw=network(3).eval(); yaw.load_state_dict(yaw_data['actor'])
    speed_data=torch.load(speed,weights_only=True,map_location='cpu')
    if list(speed_data['options'].items())!=list(OPTIONS.items()): raise ValueError('timing action mismatch')
    actor=net(4).eval(); actor.load_state_dict(speed_data['actor'])
    @torch.no_grad()
    def yaw_pick(det,cls):
        return ANGLES[int(yaw(states([dict(detection=det.position_m,class_id=cls)])).argmax())]
    env=act.make_env(device='cpu',task='sorting_shape_color')
    try:
        pred=load_predictions(CHECKPOINT,env.device)
        path=dest/f'shard{shard}.jsonl'
        if path.exists(): raise FileExistsError(path)
        with path.open('x',buffering=1,encoding='utf8') as log:
            for seed in list(SEEDS)[shard::4]:
                probe=Sorter(env,pred,seed)
                if len(probe.opening_objects)!=9: raise ValueError((seed,'opening detection'))
                layout=probe.layout_seed
                order=list(ALL); random.Random(seed*104729+91).shuffle(order)
                runs={}
                for mode in order:
                    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
                    sorter=RuntimeSorter(env,pred,seed,layout_seed=layout,yaw_selector=yaw_pick)
                    if len(sorter.opening_objects)!=9 or sorter.entity_slot!=probe.entity_slot:
                        raise ValueError((seed,mode,'layout identity mismatch'))
                    sorter.mode,sorter.actor,sorter.decisions=mode,actor,[]
                    start=time.perf_counter(); raw=sorter.run(); elapsed=time.perf_counter()-start
                    placed=sum(bool(x['cycle_passed'] and x['placed']) for x in raw['final'])
                    opening=raw['opening_marks']
                    runs[mode]=dict(success=bool(raw['success'] and raw['slot_order_ok'] and placed==9),placed=placed,
                        slots_ok=bool(raw['slot_order_ok']),steps=raw['steps'],sim_s=raw['steps']*env.sim_dt*env._n_phys_per_ctrl,
                        elapsed_s=elapsed,attempts=len(raw['attempts']),layout=opening['layout_seed'],slots=opening['true_slots'],
                        initial=raw['initial_positions_m'],targets=[x['position_m'] for x in opening['targets']],
                        options=[d['option'] for d in sorter.decisions])
                base=runs['baseline']
                for mode,row in runs.items():
                    if row['layout']!=layout or row['slots']!=base['slots'] or any(
                        not np.allclose(row[k],base[k],atol=1e-5,rtol=0) for k in ('initial','targets')):
                        raise ValueError((seed,mode,'pair fingerprint mismatch'))
                print(json.dumps(dict(seed=seed,layout=layout,runs=runs),allow_nan=False),file=log)
                print(f'confirmation shard={shard} seed={seed} success='+','.join(f'{k}:{runs[k]["success"]}' for k in ALL),flush=True)
    finally: env.close()

def exact_two_sided(w,l):
    n=w+l
    return 1. if n==0 else min(1.,2*sum(math.comb(n,k) for k in range(min(w,l)+1))/2**n)

def summarize():
    dest=OUT/'confirmation60'
    rows=[]
    for shard in range(4): rows.extend(json.loads(s) for s in (dest/f'shard{shard}.jsonl').read_text().splitlines())
    if {r['seed'] for r in rows}!=set(SEEDS) or len(rows)!=60: raise ValueError('confirmation set incomplete/duplicated')
    if len({r['layout'] for r in rows})!=60: raise ValueError('duplicate layouts')
    earlier={v for v in json.loads((OUT/'layouts.json').read_text()).values()}
    earlier.update(json.loads(line)['run']['layout'] for line in (OUT/'train.jsonl').read_text().splitlines())
    for file in (ROOT/'holdout120/layouts.json',ROOT/'tempo_screen/holdout60/rows.jsonl'):
        if file.suffix=='.json': earlier.update(json.loads(file.read_text()).values())
        else:
            for line in file.read_text().splitlines():
                earlier.add(json.loads(line)['layout_seed'])
    if earlier & {r['layout'] for r in rows}: raise ValueError('confirmation layout overlaps earlier holdouts')
    rng=np.random.default_rng(20261228); report={'n':60,'unique_layouts':60,'policies':{},'primary_comparator':'both'}
    for comparator in COMPARATORS:
        pairs=[(r['runs'][comparator],r['runs']['ppo']) for r in rows]
        a,b=zip(*pairs,strict=True)
        wins=sum(y['success'] and not x['success'] for x,y in pairs)
        losses=sum(x['success'] and not y['success'] for x,y in pairs)
        success_p=exact_two_sided(wins,losses)
        entry={'comparator':comparator,'success':{'fixed':sum(x['success'] for x in a),'ppo':sum(y['success'] for y in b),
            'ppo_wins':wins,'ppo_losses':losses,'mcnemar_exact_two_sided_p':success_p},'metrics':{}}
        for metric in ('elapsed_s','steps','sim_s','attempts'):
            diff=np.asarray([y[metric]-x[metric] for x,y in pairs],float)
            boot=diff[rng.integers(0,len(diff),size=(50000,len(diff)))].mean(axis=1)
            pos=int(np.sum(diff>0)); neg=int(np.sum(diff<0))
            entry['metrics'][metric]={'fixed_mean':float(np.mean([x[metric] for x in a])),'ppo_mean':float(np.mean([y[metric] for y in b])),
                'ppo_minus_fixed_mean':float(diff.mean()),'paired_bootstrap_95_ci':np.quantile(boot,[.025,.975]).tolist(),
                'ppo_faster_or_lower':int(np.sum(diff<0)),'fixed_faster_or_lower':int(np.sum(diff>0)),
                'sign_test_two_sided_p':exact_two_sided(pos,neg)}
        shared=[y['elapsed_s']-x['elapsed_s'] for x,y in pairs if x['success'] and y['success']]
        entry['shared_n']=len(shared)
        entry['shared_delta_s']=float(np.mean(shared)) if shared else None
        entry['shared_ci95_s']=np.quantile(rng.choice(shared,(50000,len(shared))).mean(1),[.025,.975]).tolist() if shared else None
        report['policies'][comparator]=entry
    report['ppo_option_counts']={o:sum(row['runs']['ppo']['options'].count(o) for row in rows) for o in OPTIONS}
    path=dest/'summary.json';path.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=('shard','summary'));parser.add_argument('--shard',type=int,choices=range(4))
    args=parser.parse_args()
    if args.mode=='summary': summarize()
    elif args.shard is None: parser.error('--shard is required')
    else: run_shard(args.shard)
