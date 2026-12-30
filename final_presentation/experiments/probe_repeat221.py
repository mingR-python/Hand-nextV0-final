"""Trace repeated runs of one frozen layout; no source files modified."""
import json, os, random, torch
import numpy as np
from pathlib import Path
from scripts.sorting_pick_place import Sorter, CHECKPOINT, load_predictions
from scripts import train_sorting_act as act

OUT=Path(os.environ['OUT']); OUT.mkdir(parents=True,exist_ok=False)
N=int(os.environ.get('N','24')); SEED=221; LAYOUT=1953949549
random.seed(221); np.random.seed(221); torch.manual_seed(221)
torch.set_num_threads(2)
env=act.make_env(device='cpu',task='sorting_shape_color')
try:
    preds=load_predictions(CHECKPOINT,env.device)
    allrows=[]
    for i in range(N):
        # Every repetition uses identical task/layout seed, checkpoint, device, and no recovery.
        sorter=Sorter(env,preds,SEED,layout_seed=LAYOUT)
        # isolate which global RNG stream / simulator step perturbation changes the first grip.
        result=sorter.run()
        row={'rep':i,'success':result['success'],'steps':result['steps'],'attempts':len(result['attempts']),
             'slot_order_ok':result['slot_order_ok'],'layout_seed':result['opening_marks']['layout_seed'],
             'initial_positions_m':result['initial_positions_m'],
             'attempts_detail':[{'entity_id':a.get('entity_id'),'retry_index':a.get('retry_index'),
                 'yaw':a.get('wrist_yaw_deg'),'success':a.get('success'),'reason':a.get('reason'),
                 'lift_hold_steps':a.get('lift_hold_steps'),'failure_stage':a.get('failure_stage'),
                 'grasp_samples':a.get('grasp_samples',[])} for a in result['attempts']],
             'final':result['final']}
        (OUT/f'rep-{i:03d}.json').write_text(json.dumps(row,ensure_ascii=False),encoding='utf-8')
        allrows.append({k:row[k] for k in ('rep','success','steps','attempts','slot_order_ok')})
        print(i,row['success'],row['steps'],row['attempts'],flush=True)
    (OUT/'summary.json').write_text(json.dumps(allrows,ensure_ascii=False,indent=2),encoding='utf-8')
finally:
    env.close()
