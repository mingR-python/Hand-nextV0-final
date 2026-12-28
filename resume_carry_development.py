"""Resume only unfinished adaptive-carry v3 development; never retrain or overwrite old rows.

Wall-clock results from different sessions/workers are descriptive only. Compare
success and control steps within matched layouts. This is development, not a new
confirmation set.
"""
import argparse
from collections import Counter
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import adaptive_carry_ppo as app

MODES = ('ppo', '0', '1', '2', '3')
RESUME = app.D / 'dev_resume'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines() if line.strip()]


def validate_scene(row):
    if set(row) != set(MODES):
        raise ValueError('Missing/extra comparison strategy')
    base = row['ppo']
    if base['seed'] not in app.DEV:
        raise ValueError('Unexpected development seed')
    for mode, r in row.items():
        if r['strategy'] != mode or r['seed'] != base['seed'] or r['layout'] != base['layout']:
            raise ValueError('Strategy/seed/layout mismatch')
        if len(r['final']) != 9 or r['slots'] != base['slots']:
            raise ValueError('Missing objects or slot mismatch')
        np.testing.assert_allclose(r['targets'], base['targets'], atol=1e-5, rtol=0)
        if 'initial' in r and 'initial' in base:
            np.testing.assert_allclose(r['initial'], base['initial'], atol=1e-5, rtol=0)
        strict = all(v['cycle_passed'] and v['position_ok'] and v['upright_ok'] for v in r['final'])
        if bool(r['ok']) and not bool(strict):
            raise ValueError('Marked success without all nine strict placements')
        if not r.get('slot_order_ok',True):
            raise ValueError('Slot order failed')
        if mode != 'ppo' and any(d['action'] != int(mode) for d in r['choices']):
            raise ValueError('Fixed action comparison changed')
    return base['seed']


def saved_rows():
    result = read_jsonl(app.D / 'dev.jsonl')
    for path in sorted(RESUME.glob('shard*.jsonl')):
        result.extend(read_jsonl(path))
    seeds = [validate_scene(r) for r in result]
    if len(set(seeds)) != len(seeds):
        raise ValueError('Duplicate development scene')
    if len({r['ppo']['layout'] for r in result}) != len(result):
        raise ValueError('Duplicate development layout')
    return result


def prepare():
    RESUME.mkdir(exist_ok=False)
    prior = saved_rows()
    manifest = dict(
        checkpoint=str(app.D / 'actor_64.pt'), levels=list(app.LEVELS),
        original_complete_seeds=sorted(validate_scene(r) for r in prior),
        pending_seeds=[s for s in app.DEV if s not in {r['ppo']['seed'] for r in prior}],
        dependencies={str(p): digest(p) for p in (
            Path(__file__).resolve(), Path(app.__file__).resolve(), Path('upright_sorter.py'),
            Path('full_tempo_ppo.py'), Path('probe_tempo_holdout.py'),
            Path('scripts/sorting_pick_place.py'), app.D / 'actor_64.pt',
            app.ROOT / 'model/actor.pt', app.CHECKPOINT, app.D / 'dev.jsonl')},
        note='Resume of incomplete development. Concurrent timing is descriptive, not proof of speed.',
    )
    (RESUME / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf8')
    print(json.dumps(manifest, indent=2))


def run(shard, shards):
    torch.set_num_threads(1)
    torch.manual_seed(1729)
    manifest = json.loads((RESUME / 'manifest.json').read_text(encoding='utf8'))
    for path, expected in manifest['dependencies'].items():
        if digest(Path(path)) != expected:
            raise ValueError(f'Frozen dependency changed: {path}')
    remaining = manifest['pending_seeds'][shard::shards]
    if not remaining:
        raise ValueError('Empty shard')
    reference = json.loads((app.ROOT / 'full/ppo/summary.json').read_text())
    if digest(app.CHECKPOINT) != reference['checkpoint_sha256']:
        raise ValueError('BC-T changed')
    if digest(app.ROOT / 'model/actor.pt') != reference['yaw_sha256']:
        raise ValueError('Yaw actor changed')
    actor = app.model(4).eval().requires_grad_(False)
    checkpoint = torch.load(app.D / 'actor_64.pt', map_location='cpu', weights_only=True)
    if tuple(checkpoint['levels']) != app.LEVELS:
        raise ValueError('Action mapping changed')
    actor.load_state_dict(checkpoint['actor'])
    yaw = app.network(3).eval().requires_grad_(False)
    payload = torch.load(app.ROOT / 'model/actor.pt', map_location='cpu', weights_only=True)
    if tuple(payload['angles']) != app.ANGLES:
        raise ValueError('Yaw actions changed')
    yaw.load_state_dict(payload['actor'])

    @torch.no_grad()
    def select(detection, cls):
        return app.ANGLES[int(yaw(app.states([dict(detection=detection.position_m, class_id=cls)])).argmax())]

    train = read_jsonl(app.D / 'train.jsonl')
    excluded = {r['layout'] for r in train}
    excluded.update(r['ppo']['layout'] for r in saved_rows())
    env = app.act.make_env(device='cpu', task='sorting_shape_color')
    try:
        predictions = app.load_predictions(app.CHECKPOINT, env.device)
        with (RESUME / f'shard{shard}.jsonl').open('x', buffering=1, encoding='utf8') as log:
            for seed in remaining:
                probe = app.Sorter(env, predictions, seed)
                if len(probe.opening_objects) != 9 or probe.layout_seed in excluded:
                    raise ValueError('Invalid or leaked development layout')
                excluded.add(probe.layout_seed)
                order = list(MODES)
                random.Random(seed).shuffle(order)
                runs = {}
                for strategy in order:
                    random.seed(seed)
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                    s = app.Adaptive(env, predictions, seed, layout_seed=probe.layout_seed, yaw_selector=select)
                    if s.entity_slot != probe.entity_slot or len(s.opening_objects) != 9:
                        raise ValueError('Opening mismatch')
                    np.testing.assert_allclose(s.initial_positions, probe.initial_positions, atol=1e-5, rtol=0)
                    s.mode, s.policy, s.strategy, s.batch, s.correct = 'approach', actor, strategy, [], True
                    start = time.perf_counter()
                    r = s.run()
                    elapsed = time.perf_counter() - start
                    if len(r['final']) != 9 or len(s.decisions) != len(r['attempts']):
                        raise ValueError('Missing object/attempt')
                    ok = bool(r['success'] and r['slot_order_ok'] and all(
                        v['cycle_passed'] and v['position_ok'] and v['upright_ok'] for v in r['final']))
                    runs[strategy] = dict(seed=seed, layout=probe.layout_seed, strategy=strategy,
                        ok=ok, elapsed=elapsed, steps=s.steps, attempts=len(s.decisions), choices=s.batch,
                        final=r['final'], slots=r['opening_marks']['true_slots'],
                        targets=[t['position_m'] for t in r['opening_marks']['targets']],
                        initial=r['initial_positions_m'], session='resume', shard=shard,
                        slot_order_ok=r['slot_order_ok'])
                    print('MODE', shard, seed, strategy, ok, s.steps, flush=True)
                validate_scene(runs)
                print(json.dumps(runs, allow_nan=False), file=log)
                print('SCENE', shard, seed, {m: (r['ok'], r['steps']) for m, r in runs.items()}, flush=True)
    finally:
        env.close()


def summarize():
    rows = saved_rows()
    if {validate_scene(r) for r in rows} != set(app.DEV):
        raise ValueError(f'Incomplete development: {len(rows)}/{len(app.DEV)}')
    training_layouts = {r['layout'] for r in read_jsonl(app.D / 'train.jsonl')}
    if training_layouts.intersection(r['ppo']['layout'] for r in rows):
        raise ValueError('Training/development overlap')
    report = dict(n=len(rows), status='development only', policies={})
    for m in MODES:
        rs = [r[m] for r in rows]
        report['policies'][m] = dict(success=sum(r['ok'] for r in rs),
            mean_steps=float(np.mean([r['steps'] for r in rs])),
            mean_attempts=float(np.mean([r['attempts'] for r in rs])),
            action_counts=dict(Counter(c['action'] for r in rs for c in r['choices'])))
    fixed = [r['3'] for r in rows]
    ppo = [r['ppo'] for r in rows]
    same = sum([d['action'] for d in a['choices']] == [d['action'] for d in b['choices']]
               for a,b in zip(ppo, fixed))
    report['ppo_vs_fixed_fastest'] = dict(same_action_sequence_scenes=same,
        same_steps_and_success_scenes=sum(a['steps']==b['steps'] and a['ok']==b['ok'] for a,b in zip(ppo,fixed)),
        ppo_wins=sum(a['ok'] and not b['ok'] for a,b in zip(ppo,fixed)),
        ppo_losses=sum(b['ok'] and not a['ok'] for a,b in zip(ppo,fixed)),
        step_differences=[a['steps']-b['steps'] for a,b in zip(ppo,fixed)])
    report['note'] = 'If PPO duplicates a fixed action, improved baseline timing is not evidence of an adaptive PPO gain. Session timing is not pooled.'
    (RESUME/'summary.json').write_text(json.dumps(report, indent=2)+'\n',encoding='utf8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('prepare','shard','summary'))
    parser.add_argument('--shard', type=int, choices=(0,1))
    args = parser.parse_args()
    if args.mode == 'prepare': prepare()
    elif args.mode == 'summary': summarize()
    elif args.shard is None: parser.error('--shard required')
    else: run(args.shard,2)
