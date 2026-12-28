"""HandV2: on-policy one-decision PPO for frozen BC-T grasps."""
import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

ANGLES = (0, -35, 35)


def network(outputs):
    return nn.Sequential(nn.Linear(6, 32), nn.Tanh(), nn.Linear(32, outputs))


def update(actor, critic, optimizer, x, actions, old_logp, rewards):
    # Every macro action terminates: no bootstrap from the next layout.
    adv = rewards - critic(x).squeeze(-1).detach()
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-6)
    before = actor[-1].weight.detach().clone()
    for _ in range(6):
        dist = Categorical(logits=actor(x))
        ratio = (dist.log_prob(actions) - old_logp).exp()
        surrogate = torch.minimum(ratio * adv, ratio.clamp(.8, 1.2) * adv)
        value_loss = (critic(x).squeeze(-1) - rewards).square().mean()
        loss = -surrogate.mean() + .5 * value_loss - .015 * dist.entropy().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_([*actor.parameters(), *critic.parameters()], .5, error_if_nonfinite=True)
        optimizer.step()
    return (actor[-1].weight.detach() - before).abs().max().item()


def episode(env, seed, cls, actor, device, mode):
    random.seed(seed)
    np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)
    env.episode_count = cls
    env.yaw_deg = 0
    env.reset(seed=seed)
    x, y = map(float, env.origin[:2])
    state = [(x-.4)*5, y*5, (math.hypot(x,y)-.4)*5, *[float(cls == i) for i in range(3)]]
    with torch.no_grad():
        dist = Categorical(logits=actor(torch.tensor(state, device=device)))
        action = dist.sample() if mode == 'train' else dist.probs.argmax()
        if mode == 'bc':
            action = torch.zeros_like(action)
        logp = dist.log_prob(action).item()
    idx = action.item()
    if idx:
        env.set_yaw(ANGLES[idx])
    target = np.asarray(env.obj_initial_xy).reshape(-1).tolist()
    zero = np.zeros(env.action_space.shape, dtype=np.float32)
    failures = 0
    while True:
        _, _, term, trunc, info = env.step(zero)
        failures += int(not info['ik_ok'])
        if term or trunc:
            break
    return dict(seed=seed, cls=cls, target=target, state=state, action=idx, yaw=ANGLES[idx],
                logp=logp, success=bool(info['success']), steps=int(env.step_idx),
                push=float(info['max_push_m']), ik_failures=failures)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cuda', choices=['cpu','cuda'])
    p.add_argument('--sim', default='cpu', choices=['cpu','cuda'])
    p.add_argument('--batch', type=int, default=48)
    p.add_argument('--updates', type=int, default=12)
    p.add_argument('--pairs', type=int, default=120)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    assert 0 < args.batch * args.updates < 100000 and args.pairs > 0
    torch.set_num_threads(1)
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(42)
    (args.out/"config.json").write_text(json.dumps({"device":device,"sim":args.sim,"batch":args.batch,"updates":args.updates,"pairs":args.pairs,"angles":ANGLES},indent=2))
    actor, critic = network(len(ANGLES)).to(device), network(1).to(device)
    nn.init.zeros_(actor[-1].weight)
    nn.init.zeros_(actor[-1].bias)
    with torch.no_grad():
        actor[-1].bias[0] = .5
    optimizer = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=.005)
    print('PPO', next(actor.parameters()).device, 'sim', args.sim, flush=True)
    from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv
    env = ResidualGraspEnv(device=args.sim)
    try:
        with (args.out/'train.jsonl').open('x', buffering=1) as log:
            for step in range(args.updates):
                rows = []
                for i in range(step*args.batch, (step+1)*args.batch):
                    row = episode(env, 140000+i, i%3, actor, device, 'train')
                    print(json.dumps(row, allow_nan=False), file=log)
                    rows.append(row)
                def batch(key, dtype=torch.float32):
                    return torch.tensor([r[key] for r in rows], device=device, dtype=dtype)
                change = update(actor, critic, optimizer, batch('state'), batch('action',torch.long),
                                batch('logp'), batch('success'))
                print('update', step+1, 'success', sum(r['success'] for r in rows), 'of',len(rows),
                      'actor_delta',change, 'device',device, flush=True)
                torch.save({'actor':actor.state_dict(),'angles':ANGLES,'update':step+1},args.out/f'yaw_{step+1}.pt')
        actor.eval()
        pairs = []
        with (args.out/'pairs.jsonl').open('x', buffering=1) as log:
            for i in range(args.pairs):
                order = ('ppo','bc') if i%2 else ('bc','ppo')
                pair = {m:episode(env,240000+i,i%3,actor,device,m) for m in order}
                pair['matched'] = bool(np.allclose(pair['bc']['target'],pair['ppo']['target'],atol=.001,rtol=0))
                print(json.dumps(pair, allow_nan=False), file=log)
                if pair['matched']:
                    pairs.append(pair)
        wins = sum(r['ppo']['success'] and not r['bc']['success'] for r in pairs)
        losses = sum(r['bc']['success'] and not r['ppo']['success'] for r in pairs)
        n = wins + losses
        prob = min(1., 2*sum(math.comb(n,k)/2**n for k in range(min(wins,losses)+1)))
        result = dict(matched=len(pairs),unmatched=args.pairs-len(pairs),wins=wins,losses=losses,p=prob,
                      changed=sum(r['ppo']['action']!=0 for r in pairs),
                      **{m:sum(r[m]['success'] for r in pairs) for m in ('bc','ppo')})
        print(result)
        (args.out/'summary.json').write_text(json.dumps(result,indent=2))
    finally:
        env.close()


if __name__ == '__main__':
    main()
