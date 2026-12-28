import json
from pathlib import Path
from scripts.sorting_pick_place import Sorter, act, bct, CHECKPOINT, load_predictions

root = Path('outputs/paired_yaw_v1/holdout120')
previous = json.loads((root.parent/'full/ppo/summary.json').read_text())
assert bct.file_hash(CHECKPOINT) == previous['checkpoint_sha256']
assert bct.file_hash(root.parent/'model/actor.pt') == previous['yaw_sha256']
env = act.make_env(device='cpu',task='sorting_shape_color')
layouts = {}
try:
    preds = load_predictions(CHECKPOINT,env.device)
    with (root/'openings.jsonl').open('x',buffering=1) as log:
        for seed in range(912000,912120):
            sorter = Sorter(env,preds,seed)
            print(json.dumps(dict(seed=seed,samples=sorter.opening_samples)),file=log)
            if len(sorter.opening_objects)!=9 or sorter.layout_seed in layouts.values():
                raise ValueError(f'invalid or duplicate opening {seed}')
            layouts[seed]=sorter.layout_seed
finally:
    env.close()
with (root/'layouts.json').open('x') as f:
    json.dump(layouts,f,indent=2)
print('Accepted',len(layouts))
