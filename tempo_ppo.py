"""Single-grasp tempo PPO pilot. One on-policy decision per complete attempt."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from scripts import train_sorting_act as act
from scripts.reinforcement_learning.skrl.time_scaled_env import TimeScaledGraspEnv
from yaw_ppo import update

# Preserve the final hold in every option. Old action 0.8 meant duration x0.72.
OPTIONS = {'original': (0, 0, 0, 0, 0), 'approach': (.8, 0, 0, 0, 0),
           'transit': (.8, 0, 0, .8, 0), 'fast': (.8, .8, .8, .8, 0)}


class TempoEnv(TimeScaledGraspEnv):
    def _base_at(self, step_idx):
        start = 0
        for phase, (n, original) in enumerate(zip(self.phase_steps, act.PHASE_STEPS)):
            if step_idx < n:
                progress = (step_idx + 1) / n
                index = round(step_idx * (original - 1) / (n - 1))
                row = self.prediction[start + index]
                origin = act.blend_origin(self.home, self.origin, phase, progress)
                return row[:3] + origin, row[3:], phase, progress
            step_idx -= n
            start += original
        raise IndexError(step_idx)


def check_original(env):
    env._apply_time_scale(np.zeros(5))
    for i, (phase, progress) in enumerate(act.SCHEDULE):
        wrist, fingers, p, t = env._base_at(i)
        row = env.prediction[i]
        assert p == phase and np.isclose(t, progress, atol=1e-7)
        expected_wrist = row[:3] + act.blend_origin(env.home, env.origin, p, t)
        assert torch.allclose(wrist, expected_wrist, atol=1e-7, rtol=0)
        assert torch.allclose(fingers, row[3:], atol=1e-7, rtol=0)


def joints(env):
    return torch.cat([env._last_state[k]['qpos'].flatten() for k in ('manipulator', 'gripper')]).clone()


def rollout(env, seed, cls, actor, device, mode, warm=False):
    env.episode_count = cls
    env.reset(seed=seed)
    if seed == 410000:
        check_original(env)
    xy = np.asarray(env.detection.position_m[:2])
    offsets = [np.subtract(d.position_m[:2], xy) for d in env.visible_detections
               if d is not env.detection and d.position_m is not None]
    nearest = min(offsets, key=np.linalg.norm) if offsets else np.zeros(2)
    state = [float(xy[0]-.4)*5, float(xy[1])*3, *np.eye(3)[cls].tolist(),
             *np.clip(nearest*5, -2, 2).tolist(), len(offsets)/8]
    with torch.no_grad():
        logits = actor(torch.tensor(state, dtype=torch.float32, device=device))
        dist = Categorical(logits=logits)
        if mode == 'train':
            idx = int(dist.sample())
        elif mode == 'ppo':
            idx = int(logits.argmax())
        else:
            idx = list(OPTIONS).index(mode)
        logp = float(dist.log_prob(logits.new_tensor(idx, dtype=torch.long)))
    name = list(OPTIONS)[idx]
    action = np.array(OPTIONS[name], dtype=np.float32)
    bodies = env.env.objects
    initial = torch.stack([e.get_pos().flatten() for e in bodies]).clone()
    neighbors = [i for i,e in enumerate(bodies) if e.idx != env.entity.idx]
    slots = list(map(int, env.env.object_slots))
    previous = joints(env)
    travel = torch.zeros_like(previous)
    opposed = False
    drift = neighbor = ik = 0
    start = time.perf_counter()
    while True:
        _, _, done, truncated, info = env.step(action)
        phase = env.phase_at(env.step_idx - 1)
        current = joints(env)
        travel += (current - previous).abs()
        previous = current
        ik += int(not info['ik_ok'])
        bits = int(info['contacts'])
        opposed |= bool(bits & 1 and bits & 14)
        if not opposed and phase in (1, 2):
            drift = max(drift, info['push_m']*1000)
        positions = torch.stack([bodies[i].get_pos().flatten()[:2] for i in neighbors])
        neighbor = max(neighbor, float((positions-initial[neighbors,:2]).norm(dim=1).max())*1000)
        if done or truncated:
            break
    elapsed = time.perf_counter() - start
    success = bool(info['success'])
    arm, hand = float(travel[:7].sum()), float(travel[7:].sum())
    # Never pay an early failure for finishing quickly. Displacement is a proxy, not contact count.
    reward = (1 + (125-env.step_idx)/125 if success else -1) - .2*min(neighbor/30, 1) - .1*min(drift/30, 1) - .005*(arm+hand) - .01*min(ik, 10)
    return dict(seed=seed, cls=cls, entity=int(env.entity.idx), initial=initial.tolist(), slots=slots,
                state=state, action=idx, option=name, logp=logp, reward=reward, success=success,
                planned=env.total_steps, steps=env.step_idx, rollout_s=elapsed, arm_rad=arm, hand_rad=hand,
                neighbor_mm=neighbor, pre_opposition_mm=drift, ik=ik)


def model(outputs, device):
    return nn.Sequential(nn.Linear(8, 32), nn.Tanh(), nn.Linear(32, outputs)).to(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--updates', type=int, default=8)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--pairs', type=int, default=48)
    parser.add_argument('--device', choices=['cuda','cpu'], default='cuda')
    args = parser.parse_args()
    if args.updates < 1 or args.batch < 2 or args.pairs < 1 or args.batch*args.updates >= 100000:
        parser.error('invalid trial sizes or overlapping seed ranges')
    torch.manual_seed(31)
    torch.set_num_threads(1)
    actor, critic = model(len(OPTIONS), args.device), model(1, args.device)
    nn.init.zeros_(actor[-1].weight)
    nn.init.zeros_(actor[-1].bias)
    opt = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=.003)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/'config.json').write_text(json.dumps(dict(vars(args), options=OPTIONS), default=str))
    env = TempoEnv(device='cpu')
    try:
        with (args.out/'train.jsonl').open('x', buffering=1) as log:
            for u in range(args.updates):
                rows = []
                for i in range(u*args.batch, (u+1)*args.batch):
                    r = rollout(env, 410000+i, i%3, actor, args.device, 'train')
                    print(json.dumps(r, allow_nan=False), file=log)
                    rows.append(r)
                def batch(k, dtype=torch.float32):
                    return torch.tensor([r[k] for r in rows], dtype=dtype, device=args.device)
                change = update(actor, critic, opt, batch('state'), batch('action',torch.long), batch('logp'), batch('reward'))
                print('update',u+1,'actor_delta',change,'success',sum(r['success'] for r in rows),flush=True)
                torch.save(dict(actor=actor.state_dict(), options=OPTIONS), args.out/f'tempo_{u+1}.pt')
        modes = [*OPTIONS, 'ppo']
        matched = []
        with (args.out/'pairs.jsonl').open('x', buffering=1) as log:
            for i in range(args.pairs):
                j = i % len(modes)
                group = {m: rollout(env, 510000+i, i%3, actor, args.device, m) for m in modes[j:]+modes[:j]}
                b = group['original']
                ok = all(r['entity']==b['entity'] and r['slots']==b['slots'] and
                         np.allclose(r['initial'], b['initial'], atol=1e-5, rtol=0) for r in group.values())
                print(json.dumps(dict(matched=ok, runs=group), allow_nan=False), file=log)
                if ok:
                    matched.append(group)
        shared = [g for g in matched if all(r['success'] for r in g.values())]
        summary = dict(matched=len(matched), excluded=args.pairs-len(matched), all_success=len(shared))
        for m in modes:
            summary[m] = dict(success=sum(g[m]['success'] for g in matched),
                              choices={k:sum(g[m]['option']==k for g in matched) for k in OPTIONS})
            for label, subset in [('all', matched), ('shared_success', shared)]:
                summary[m][label] = {k:float(np.mean([g[m][k] for g in subset])) for k in
                                      ('steps','rollout_s','arm_rad','hand_rad','neighbor_mm','pre_opposition_mm','ik')} if subset else None
        (args.out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
        print(summary)
    finally:
        env.close()


if __name__ == '__main__':
    main()
