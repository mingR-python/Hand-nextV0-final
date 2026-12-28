"""PPO in a one-step empirical environment; evaluate on independent probe_v2 rows."""
import argparse
import json
import math
from pathlib import Path

import torch
from torch.distributions import Categorical
from yaw_ppo import ANGLES, network, update

KEYS = ('base', 'minus', 'plus', 'repeat_a', 'repeat_b')
ROOT = Path('outputs/today02')


def load(folder):
    rows = [json.loads(line) for line in (folder/'rows.jsonl').read_text().splitlines()]
    for r in rows:
        if not r['identity_ok'] or any(r[k].get('physics_error') for k in KEYS):
            raise ValueError(f"invalid trial: {r['seed']}")
    if not rows or len({r['seed'] for r in rows}) != len(rows):
        raise ValueError('missing or duplicate layouts')
    return rows


def states(rows):
    result = []
    for r in rows:
        x, y = r['detection'][:2]
        result.append([(x-.4)*5, y*5, (math.hypot(x,y)-.4)*5,
                       *[float(r['class_id']==i) for i in range(3)]])
    return torch.tensor(result, dtype=torch.float32)


def train(rows, seed):
    torch.manual_seed(seed)
    actor, critic = network(3), network(1)
    opt = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=.004)
    x = states(rows)
    # Average repeated zero-angle trials. No charge for normal transport.
    def score(t):
        return float(t['success']) - .2*min(t['ik_failures']/10, 1)
    table = torch.tensor([[score(r[k]) for k in KEYS] for r in rows])
    table[:,0] = table[:,[0,3,4]].mean(1)
    # Subtract a state-only baseline to cancel easy layouts and universal failures.
    reward = table[:,:3] - table[:,:3].mean(1, keepdim=True)
    for _ in range(80):
        with torch.no_grad():
            dist = Categorical(logits=actor(x))
            a = dist.sample()
            logp = dist.log_prob(a)
            ret = reward.gather(1, a[:,None]).flatten()
        update(actor, critic, opt, x, a, logp, ret)
    return actor.eval()


@torch.no_grad()
def evaluate(rows, actions):
    x = states(rows)
    policies = {'ppo': actions, 'zero': [0]*len(rows), 'plus': [2]*len(rows),
                'minus': [1]*len(rows), 'near_plus': (2*(x[:,2]<0)).tolist()}
    selected = {k:[r[KEYS[i]] for r,i in zip(rows,v,strict=True)] for k,v in policies.items()}
    stats = {}
    for name, trials in selected.items():
        wins = sum(p['success'] and not t['success'] for p,t in zip(selected['ppo'],trials))
        losses = sum(t['success'] and not p['success'] for p,t in zip(selected['ppo'],trials))
        n = wins+losses
        pval = min(1., 2*sum(math.comb(n,k) for k in range(min(wins,losses)+1))/2**n)
        stats[name] = dict(success=sum(t['success'] for t in trials),
                           ik_failed_steps=sum(t['ik_failures'] for t in trials),
                           ik_affected=sum(t['ik_failures']>0 for t in trials),
                           ppo_wins=wins, ppo_losses=losses, p_success=round(pval,5))
    return dict(n=len(rows), counts=[actions.count(i) for i in range(3)], policies=stats)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    parser.add_argument('--test',type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    groups = [load(ROOT/f'probe_{s}') for s in ('a','b_resume','c')]
    rows = sum(groups, [])
    seeds = {r['seed'] for r in rows}
    assert len(seeds)==len(rows)==300 and ANGLES==(0,-35,35)
    if args.test:
        summary = json.loads((args.test/'summary.json').read_text())
        new = load(args.test)
        expected = set(range(871200,871260))
        if summary['layouts_identity_ok'] != 60 or summary['layouts_total'] != 60 or {r['seed'] for r in new} != expected:
            raise ValueError('Incomplete or mismatched 60-layout holdout')
        assert seeds.isdisjoint(r['seed'] for r in new)
        actor = network(3)
        actor.load_state_dict(torch.load(args.out/'actor.pt',weights_only=True)['actor'])
        actions = actor(states(new)).argmax(1).tolist()
        report = evaluate(new,actions)
        dest = args.test/'evaluation_complete.json'
    else:
        args.out.mkdir(parents=True,exist_ok=False)
        report = {}
        for seed in (42,43,44):
            actions = []
            for i, held in enumerate(groups):
                actor = train(sum(groups[:i]+groups[i+1:],[]), seed)
                actions.extend(actor(states(held)).argmax(1).tolist())
            report[seed] = evaluate(rows, actions)
        # Preassigned training seed, not the best fold or best initialization.
        actor = train(rows,42)
        torch.save(dict(actor=actor.state_dict(),angles=ANGLES,seed=42),args.out/'actor.pt')
        dest = args.out/'cross_validation.json'
    print(report,flush=True)
    with dest.open('x') as f:
        json.dump(report,f,indent=2)


if __name__=='__main__':
    main()
