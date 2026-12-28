"""WSL pilot: paired nine-object tempo options with frozen BC-T and yaw PPO."""
import hashlib
import json
import random
from itertools import groupby
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from scripts.sorting_pick_place import Sorter, CHECKPOINT, Command, PHASES, act, load_predictions
from yaw_ppo import network, ANGLES
from paired_yaw_ppo import states

ROOT = Path('outputs/paired_yaw_v1')
OPTIONS = {'baseline': (), 'approach': (PHASES[0],), 'carry': ('搬运到分类区',),
           'both': (PHASES[0], '搬运到分类区')}


def retime(commands, stages):
    result = []
    for stage, group in groupby(commands, key=lambda c: c.stage):
        block = list(group)
        if stage not in stages:
            result.extend(block)
            continue
        n = max(2, round(len(block)*.9))
        result.append(block[0])
        for i in range(1, n-1):
            j, rem = divmod(i*(len(block)-1), n-1)
            a, b = block[j:j+2]
            f = rem/(n-1)
            result.append(Command(stage, a.wrist.lerp(b.wrist,f), a.fingers.lerp(b.fingers,f)))
        result.append(block[-1])
    return result


class TempoSorter(Sorter):
    stages = ()

    def grasp_commands(self, *args, **kwargs):
        commands, offset = super().grasp_commands(*args, **kwargs)
        return retime(commands, self.stages), offset

    def place_commands(self, *args, **kwargs):
        return retime(super().place_commands(*args, **kwargs), self.stages)


def positions(obs):
    return torch.cat([obs['state'][part]['qpos'].flatten() for part in ('manipulator','gripper')]).clone()


def measure(sorter):
    env = sorter.env
    original = env.step
    prev = positions(sorter.obs)
    travel = torch.zeros_like(prev)
    peak = 0.
    count = 0

    def step(*args, **kwargs):
        nonlocal prev, peak, count
        ret = original(*args, **kwargs)
        now = positions(ret[0])
        dq = (now-prev).abs()
        travel.add_(dq)
        peak = max(peak, 20*float(dq.max()))
        prev = now
        count += 1
        return ret

    env.step = step
    try:
        result = sorter.run()
    finally:
        env.step = original
    if count != result['steps'] or travel.numel()!=23:
        raise RuntimeError((count,result['steps'],travel.shape))
    opening = result['opening_marks']
    placed = sum(x['placed'] and x['cycle_passed'] for x in result['final'])
    return dict(success=bool(result['success'] and result['slot_order_ok'] and placed==9),
                slots_ok=result['slot_order_ok'], placed=placed, steps=count, attempts=len(result['attempts']),
                arm_rad=float(travel[:7].sum()), hand_rad=float(travel[7:].sum()),
                peak_interval_rad_s=peak, layout=opening['layout_seed'], slots=opening['true_slots'],
                initial=result['initial_positions_m'], targets=[x['position_m'] for x in opening['targets']],
                yaws=[a.get('wrist_yaw_deg') for a in result['attempts']])


def main():
    torch.set_num_threads(1)
    actor_path = ROOT/'model/actor.pt'
    ref = json.loads((ROOT/'full/ppo/summary.json').read_text())
    for path, key in [(CHECKPOINT,'checkpoint_sha256'), (actor_path,'yaw_sha256')]:
        if hashlib.sha256(path.read_bytes()).hexdigest()!=ref[key]:
            raise ValueError(path)
    payload = torch.load(actor_path, weights_only=True, map_location='cpu')
    assert tuple(payload['angles']) == ANGLES
    actor = network(len(ANGLES)).eval()
    actor.load_state_dict(payload['actor'])

    @torch.no_grad()
    def yaw(detection, class_id):
        x = states([dict(detection=detection.position_m, class_id=class_id)])
        return ANGLES[int(actor(x).argmax())]

    out = ROOT/'tempo_screen/full_v2'
    out.mkdir(parents=True, exist_ok=False)
    env = act.make_env(device='cpu',task='sorting_shape_color')
    rows = []
    try:
        predictions = load_predictions(CHECKPOINT,env.device)
        with (out/'rows.jsonl').open('x', buffering=1) as log:
            for seed in range(930000,930012):
                opening = Sorter(env,predictions,seed)
                if len(opening.opening_objects)!=9:
                    raise ValueError(seed)
                order = list(OPTIONS)
                random.Random(seed).shuffle(order)
                runs = {}
                for name in order:
                    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
                    sorter = TempoSorter(env,predictions,seed,layout_seed=opening.layout_seed,yaw_selector=yaw)
                    if len(sorter.opening_objects)!=9 or sorter.entity_slot!=opening.entity_slot:
                        raise ValueError((seed,name,'opening'))
                    sorter.stages = OPTIONS[name]
                    r = runs[name] = measure(sorter)
                    b = runs[order[0]]
                    if any(r[k]!=b[k] for k in ('layout','slots','targets')) or not np.allclose(r['initial'],b['initial'],atol=1e-5,rtol=0):
                        raise ValueError((seed,name,'mismatch'))
                    print(seed,name,r['placed'],r['steps'],flush=True)
                print(json.dumps(dict(seed=seed,runs=runs),allow_nan=False),file=log)
                rows.append(runs)
    finally:
        env.close()
    report = {}
    for name in OPTIONS:
        shared = [r for r in rows if r['baseline']['success'] and r[name]['success']]
        metrics = ('steps','attempts','arm_rad','hand_rad','peak_interval_rad_s')
        report[name] = dict(n=len(rows), success=sum(r[name]['success'] for r in rows),
                            slots_ok=sum(r[name]['slots_ok'] for r in rows),
                            losses=sum(r['baseline']['success'] and not r[name]['success'] for r in rows),
                            means={k:mean(r[name][k] for r in rows) for k in metrics}, shared=len(shared),
                            shared_delta={k:mean(r[name][k]-r['baseline'][k] for r in shared) for k in metrics} if shared else None)
    act.write_json(out/'summary.json',report)
    print(report)


if __name__=='__main__':
    main()
