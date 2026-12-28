"""Summarize frozen yaw policies; never treat repeated runs as new layouts."""
import json
import math
import random
import statistics
import sys
from pathlib import Path


def summarize(root):
    pairs = {}
    previous = json.loads((root.parent/'full/ppo/summary.json').read_text())
    for i in range(6):
        folder = root/f'batch{i}'
        audit = json.loads((folder/'paired_audit.json').read_text())
        if audit['failures'] or pairs.keys() & audit['per_seed'].keys():
            raise ValueError(f'invalid or duplicate audit in {folder}')
        for mode in ('bc', 'ppo'):
            s = json.loads((folder/mode/'summary.json').read_text())
            expected_actor = previous['yaw_sha256'] if mode == 'ppo' else None
            if (s['yaw_policy'] != mode or s['yaw_sha256'] != expected_actor or
                    s['checkpoint_sha256'] != previous['checkpoint_sha256'] or
                    any(s[k] for k in ('recovery','recovery_appearance','recovery_identity')) or
                    s['fixed_yaw'] is not None):
                raise ValueError(f'mismatched configuration in {folder}/{mode}')
        pairs.update(audit['per_seed'])
    if set(map(int, pairs)) != set(range(912000, 912120)):
        raise ValueError('expected exactly 120 prespecified seeds')
    rows = list(pairs.values())
    shared = [r for r in rows if r['bc']['success'] and r['ppo']['success']]
    keys = ('success', 'slot_order_ok', 'placements', 'steps', 'attempts', 'cached_attempts')

    def totals(data):
        return {m: {k: sum(r[m][k] for r in data) for k in keys} for m in ('bc', 'ppo')}

    def paired_delta(data, key):
        diffs = [r['ppo'][key]-r['bc'][key] for r in data]
        if not diffs:
            return None
        rng = random.Random(42)
        means = sorted(statistics.mean(rng.choices(diffs,k=len(diffs))) for _ in range(4000))
        return {'mean': statistics.mean(diffs), 'bootstrap_ci95': [means[99], means[3899]]}

    w = sum(r['ppo']['success'] and not r['bc']['success'] for r in rows)
    l = sum(r['bc']['success'] and not r['ppo']['success'] for r in rows)
    n = w+l
    p = min(1.,2*sum(math.comb(n,k)/2**n for k in range(min(w,l)+1)))
    return {'pairs': len(rows), 'totals': totals(rows), 'ppo_wins': w, 'ppo_losses': l,
            'p_exact_two_sided': p, 'shared_successes': len(shared), 'shared_totals': totals(shared),
            'delta_ppo_minus_bc': {k: paired_delta(rows,k) for k in ('success','steps','attempts','cached_attempts')},
            'shared_delta_ppo_minus_bc': {k: paired_delta(shared,k) for k in ('steps','attempts','cached_attempts')}}


if __name__ == '__main__':
    root = Path(sys.argv[1])
    report = json.dumps(summarize(root), indent=2)
    with (root/'holdout_summary.json').open('x') as f:
        f.write(report+'\n')
    print(report)
