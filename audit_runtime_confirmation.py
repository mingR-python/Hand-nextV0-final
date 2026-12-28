"""Report the prespecified primary comparison only after all 60 pairs exist."""
import json
from pathlib import Path
from scipy.stats import beta

ROOT = Path('outputs/paired_yaw_v1/runtime_pilot_v2/confirmation60')
EXPECTED = set(range(982000, 982060))

def loss_upper(losses, n, alpha=.05):
    """Exact one-sided upper bound for P(fixed succeeds and PPO fails)."""
    if not 0 <= losses <= n or n <= 0:
        raise ValueError('invalid loss count or sample size')
    return 1. if losses == n else float(beta.ppf(1-alpha, losses+1, n-losses))

def audit(summary, rows):
    if len(rows) != len(EXPECTED) or {r['seed'] for r in rows} != EXPECTED:
        raise ValueError('Confirmation is incomplete or contains duplicate seeds')
    if len({r['layout'] for r in rows}) != len(rows) or summary['n'] != len(rows):
        raise ValueError('Layout or summary count mismatch')
    key = summary['primary_comparator']
    if key != 'both':
        raise ValueError('Primary benchmark changed')
    results = {}
    for name, entry in summary['policies'].items():
        pairs = [(r['runs'][name], r['runs']['ppo']) for r in rows]
        losses = sum(a['success'] and not b['success'] for a,b in pairs)
        shared = sum(a['success'] and b['success'] for a,b in pairs)
        if losses != entry['success']['ppo_losses'] or shared != entry['shared_n']:
            raise ValueError(f'{name}: paired counts mismatch')
        ci = entry['shared_ci95_s']
        results[name] = dict(shared_success_n=shared, shared_delta_s=entry['shared_delta_s'],
                             shared_elapsed_ci95_s=ci, faster_on_shared_success=ci is not None and ci[1] < 0,
                             paired_losses=losses, paired_loss_rate_upper95=loss_upper(losses,len(rows)))
    return dict(primary=key, comparisons=results,
                note='Secondary comparisons are descriptive; time intervals are conditional on both succeeding. A failure-rate bound is not equivalence without a stated tolerance.')

if __name__ == '__main__':
    rows = [json.loads(x) for i in range(4) for x in (ROOT/f'shard{i}.jsonl').read_text().splitlines()]
    if len(rows) != len(EXPECTED):
        raise SystemExit(f'Incomplete: {len(rows)}/{len(EXPECTED)} pairs; no final claim.')
    result = audit(json.loads((ROOT/'summary.json').read_text()), rows)
    (ROOT/'audit.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps(result,indent=2))
