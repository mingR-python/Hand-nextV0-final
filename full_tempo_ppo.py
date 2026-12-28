"""Train per-attempt tempo on full scenes. Time and power runs are independent."""
import json
import hashlib
import random
import time
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from paired_yaw_ppo import states
from probe_tempo_energy import measure
from probe_tempo_holdout import ROOT, TempoSorter, PHASES
from scripts.sorting_pick_place import CHECKPOINT, Sorter, act, load_predictions
from yaw_ppo import ANGLES, network, update

OPTIONS = {'baseline': (), 'approach': (PHASES[0],), 'carry': ('搬运到分类区',),
           'both': (PHASES[0], '搬运到分类区')}
OUT = ROOT / 'runtime_pilot_v2'
MODES = [*OPTIONS, 'ppo']


def net(n):
    return nn.Sequential(nn.Linear(8, 32), nn.Tanh(), nn.Linear(32, n))


class RuntimeSorter(TempoSorter):
    def attempt(self, detection, entity, place, slot, previous_failures, visible=frozenset()):
        x, y = map(float, detection.position_m[:2])
        dx, dy = float(place[0])-x, float(place[1])-y
        state = [(x-.4)*5, y*3, dx*3, dy*2, *[float(detection.class_id==i) for i in range(3)],
                 min(previous_failures, 3)/3]
        if self.mode in OPTIONS:
            name, lp = self.mode, None
        else:
            with torch.no_grad():
                dist = Categorical(logits=self.actor(torch.tensor(state, dtype=torch.float32)))
                action = dist.sample() if self.mode == 'train' else dist.logits.argmax()
                lp = dist.log_prob(action).item()
                name = tuple(OPTIONS)[int(action)]
        self.stages = OPTIONS[name]
        before = self.steps
        result = super().attempt(detection, entity, place, slot, previous_failures, visible)
        self.decisions.append(dict(state=state, option=name, action=tuple(OPTIONS).index(name), logp=lp,
                                   entity=int(entity.idx), steps=self.steps-before, ok=bool(result['success']),
                                   yaw=result.get('wrist_yaw_deg')))
        return result


def main():
    torch.set_num_threads(1)
    torch.manual_seed(77)
    path = ROOT/'model/actor.pt'
    ref = json.loads((ROOT/'full/ppo/summary.json').read_text())
    for file, key in ((CHECKPOINT,'checkpoint_sha256'), (path,'yaw_sha256')):
        if hashlib.sha256(file.read_bytes()).hexdigest()!=ref[key]:
            raise ValueError(file)
    payload = torch.load(path, weights_only=True, map_location='cpu')
    assert tuple(payload['angles']) == ANGLES
    frozen = network(3).eval().requires_grad_(False)
    frozen.load_state_dict(payload['actor'])
    actor, critic = net(4), net(1)
    opt = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=.003)
    OUT.mkdir(exist_ok=False)
    env = act.make_env(device='cpu', task='sorting_shape_color')
    pred = load_predictions(CHECKPOINT, env.device)

    def yaw(det, cls):
        return ANGLES[int(frozen(states([dict(detection=det.position_m,class_id=cls)])).argmax())]

    def episode(seed, layout, mode, energy=False):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        start = time.perf_counter()
        s = RuntimeSorter(env, pred, seed, layout_seed=layout, yaw_selector=yaw)
        if len(s.opening_objects)!=9:
            raise ValueError((seed,mode,'opening'))
        s.mode, s.actor, s.decisions = mode, actor, []
        if energy:
            r = measure(s)
        else:
            raw = s.run()
            seconds = time.perf_counter()-start
            o = raw['opening_marks']
            placed = sum(v['cycle_passed'] and v['placed'] for v in raw['final'])
            r = dict(success=bool(raw['success'] and raw['slot_order_ok'] and placed==9), placed=placed,
                     slots_ok=bool(raw['slot_order_ok']), steps=raw['steps'], elapsed_s=seconds,
                     attempts=len(raw['attempts']), initial=raw['initial_positions_m'], layout=o['layout_seed'],
                     slots=o['true_slots'], targets=[t['position_m'] for t in o['targets']])
        assert r['attempts']==len(s.decisions) and r['layout']==layout
        assert mode not in OPTIONS or all(d['option']==mode for d in s.decisions)
        r.update(decisions=s.decisions, sim_s=r['steps']*env.sim_dt*env._n_phys_per_ctrl)
        return r

    seen = set()
    def opening(seed):
        s = Sorter(env,pred,seed)
        if len(s.opening_objects)!=9 or s.layout_seed in seen:
            raise ValueError((seed,'invalid or repeated layout'))
        seen.add(s.layout_seed)
        return s.layout_seed

    def compare(layouts, energy):
        rows = []
        label = 'work' if energy else 'time'
        with (OUT/f'{label}.jsonl').open('x', buffering=1) as log:
            for seed, layout in layouts.items():
                order = MODES.copy()
                random.Random(seed).shuffle(order)
                runs = {mode:episode(seed,layout,mode,energy) for mode in order}
                b = runs['baseline']
                for r in runs.values():
                    if r['slots']!=b['slots'] or any(not np.allclose(r[k],b[k],rtol=0,atol=1e-5) for k in ('initial','targets')):
                        raise ValueError((seed,'mismatch'))
                print(json.dumps(dict(seed=seed,runs=runs),allow_nan=False), file=log)
                rows.append(runs)
                print(label, seed, 'complete', flush=True)
        keys = ('steps','sim_s','attempts','work_abs_j' if energy else 'elapsed_s')
        summary = {'n':len(rows), 'choices':dict(Counter(d['option'] for r in rows for d in r['ppo']['decisions']))}
        for mode in MODES:
            pair = [r for r in rows if r['ppo']['success'] and r[mode]['success']]
            summary[mode] = dict(success=sum(r[mode]['success'] for r in rows),
                                 slots_ok=sum(r[mode]['slots_ok'] for r in rows),shared=len(pair),
                                 means={k:float(np.mean([r[mode][k] for r in rows])) for k in keys},
                                 ppo_minus_mode_shared={k:float(np.mean([r['ppo'][k]-r[mode][k] for r in pair])) for k in keys} if pair else None)
        act.write_json(OUT/f'{label}_summary.json', summary)
        print(summary, flush=True)

    try:
        with (OUT/'train.jsonl').open('x', buffering=1) as log:
            for u in range(6):
                batch = []
                for seed in range(961000+4*u,961004+4*u):
                    r = episode(seed,opening(seed),'train')
                    # Relative attempt time with a full-scene failure penalty. No credit for a short failure.
                    ret = 0. if r['success'] else -5.
                    for d in reversed(r['decisions']):
                        local = (420-d['steps'])/100 if d['ok'] else -3.
                        ret = local + .95*ret
                        d['return'] = ret
                    batch.extend(r['decisions'])
                    print(json.dumps(dict(seed=seed,run=r), allow_nan=False),file=log)
                def col(k,dtype=torch.float32):
                    return torch.tensor([d[k] for d in batch],dtype=dtype)
                delta = update(actor,critic,opt,col('state'),col('action',torch.long),col('logp'),col('return'))
                if not delta>0:
                    raise RuntimeError('No PPO update')
                torch.save(dict(actor=actor.state_dict(),options=OPTIONS,delta=delta),OUT/f'runtime_{u+1}.pt')
                print('PPO update',u+1,len(batch),delta,flush=True)
        actor.eval()
        layouts = {seed:opening(seed) for seed in range(971000,971012)}
        act.write_json(OUT/'layouts.json',layouts)
        compare(layouts,False)
        compare(layouts,True)
    finally:
        env.close()


if __name__=='__main__':
    main()
