"""Measure simulated actuator work on paired, frozen-policy timing runs."""
import argparse
import hashlib
import json
import random
from pathlib import Path


import numpy as np
import torch

from audit_tempo60 import read_rows
from paired_yaw_ppo import states
from probe_tempo_holdout import ROOT, OPTIONS, TempoSorter, exact_p, joint_pos
from scripts.sorting_pick_place import CHECKPOINT, Sorter, act, load_predictions
from yaw_ppo import ANGLES, network

OUT = ROOT / 'tempo_screen' / 'work60'
SEEDS = range(932000, 932060)
SMOKE_SEED = 933000
METRICS = ('steps', 'attempts', 'arm_rad', 'hand_rad', 'work_abs_j', 'work_pos_j', 'work_neg_j', 'arm_work_abs_j', 'hand_work_abs_j')


def measure(sorter):
    env = sorter.env
    original = env._scene_step_with_robot_hooks
    robot = env.robot
    entities = (robot.arm_ent, robot.hand_ent)
    if [e.n_dofs for e in entities] != [7, 16] or env.substeps != 1:
        raise ValueError('Expected 7 arm + 16 hand rotational DoFs and one physics substep')
    dt = env.sim_dt
    accum = torch.zeros((3, 2), dtype=torch.float64, device=env.device)
    n = 0

    def step():
        nonlocal n
        # Left-endpoint quadrature, after the action is sent and before physics advances.
        for i, e in enumerate(entities):
            power = (e.get_dofs_control_force() * e.get_dofs_velocity()).to(torch.float64)
            accum[:, i] += dt * torch.stack((power.abs().sum(), power.clamp_min(0).sum(), (-power).clamp_min(0).sum()))
        original()
        n += 1

    orig_control = env.step
    prev = joint_pos(sorter.obs)
    travel = torch.zeros_like(prev)

    def control(*args, **kwargs):
        nonlocal prev
        result = orig_control(*args, **kwargs)
        now = joint_pos(result[0])
        travel.add_((now - prev).abs())
        prev = now
        return result

    env._scene_step_with_robot_hooks = step
    env.step = control
    try:
        result = sorter.run()
    finally:
        env._scene_step_with_robot_hooks = original
        env.step = orig_control
    if n != result['steps'] * env._n_phys_per_ctrl:
        raise RuntimeError(f'Sample count mismatch: {n} vs {result["steps"]} controller steps')
    work = accum.cpu().numpy()
    if not np.isfinite(work).all() or not (work[0] > 0).all() or not np.allclose(work[0], work[1] + work[2]):
        raise RuntimeError(f'Invalid actuator work: {work}')
    opening = result['opening_marks']
    placed = sum(x['placed'] and x['cycle_passed'] for x in result['final'])
    return dict(success=bool(result['success'] and result['slot_order_ok'] and placed == 9),
                slots_ok=bool(result['slot_order_ok']), placed=placed, steps=result['steps'], attempts=len(result['attempts']),
                arm_rad=float(travel[:7].sum()), hand_rad=float(travel[7:].sum()),
                work_abs_j=float(work[0].sum()), work_pos_j=float(work[1].sum()), work_neg_j=float(work[2].sum()),
                arm_work_abs_j=float(work[0, 0]), hand_work_abs_j=float(work[0, 1]),
                physics_dt_s=dt, samples=n, layout=opening['layout_seed'], slots=opening['true_slots'],
                initial=result['initial_positions_m'], targets=[x['position_m'] for x in opening['targets']])


def run_shard(seeds, out):
    torch.set_num_threads(1)
    path = ROOT / 'model/actor.pt'
    ref = json.loads((ROOT / 'full/ppo/summary.json').read_text())
    for file, key in ((path, 'yaw_sha256'), (CHECKPOINT, 'checkpoint_sha256')):
        if hashlib.sha256(file.read_bytes()).hexdigest() != ref[key]:
            raise ValueError(f'Frozen weight mismatch: {file}')
    payload = torch.load(path, weights_only=True, map_location='cpu')
    if tuple(payload['angles']) != ANGLES:
        raise ValueError('Yaw actions changed')
    actor = network(len(ANGLES)).eval()
    actor.load_state_dict(payload['actor'])

    @torch.no_grad()
    def yaw(det, cls):
        x = states([dict(detection=det.position_m, class_id=cls)])
        return ANGLES[int(actor(x).argmax())]

    out.mkdir(parents=True, exist_ok=False)
    env = act.make_env(device='cpu', task='sorting_shape_color')
    try:
        predictions = load_predictions(CHECKPOINT, env.device)
        with (out / 'rows.jsonl').open('x', buffering=1, encoding='utf8') as log:
            for seed in seeds:
                opening = Sorter(env, predictions, seed)
                if len(opening.opening_objects) != 9:
                    raise ValueError((seed, 'opening'))
                order = list(OPTIONS)
                random.Random(seed * 7919 + 17).shuffle(order)
                runs = {}
                for name in order:
                    random.seed(seed)
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                    sorter = TempoSorter(env, predictions, seed, layout_seed=opening.layout_seed, yaw_selector=yaw)
                    if len(sorter.opening_objects) != 9 or sorter.entity_slot != opening.entity_slot:
                        raise ValueError((seed, name, 'opening mismatch'))
                    sorter.stages = OPTIONS[name]
                    runs[name] = measure(sorter)
                row = dict(seed=seed, layout_seed=opening.layout_seed, runs=runs)
                audit_pair(row)
                print(json.dumps(row, allow_nan=False), file=log)
                print(seed, {k: (v['success'], v['steps'], round(v['work_abs_j'], 2)) for k, v in runs.items()}, flush=True)
    finally:
        env.close()


def audit_pair(row):
    a, b = (row['runs'][k] for k in OPTIONS)
    if a['layout'] != row['layout_seed'] or b['layout'] != a['layout'] or len(a['slots']) != 9 or a['slots'] != b['slots']:
        raise ValueError((row['seed'], 'layout/slots'))
    for k in ('initial', 'targets'):
        if len(a[k]) != 9 or not np.allclose(a[k], b[k], rtol=0, atol=1e-5):
            raise ValueError((row['seed'], k))
    return a, b


def summarize(rows):
    expected = set(SEEDS)
    if len(rows) != len(expected) or {r['seed'] for r in rows} != expected:
        raise ValueError('Incomplete or duplicate work pairs')
    layouts = {r['layout_seed'] for r in rows}
    old = {r['runs']['baseline']['layout'] for name in ('full_v2', 'holdout60') for r in read_rows(OUT.parent / name)}
    old.update(json.loads((ROOT / 'holdout120/layouts.json').read_text()).values())
    if len(layouts) != len(rows) or layouts & old:
        raise ValueError('Layouts overlap')
    pairs = [audit_pair(r) for r in rows]

    def report(group):
        if not group:
            return {'n': 0}
        indices = np.random.default_rng(42).integers(len(group), size=(10000, len(group)))
        result = {'n': len(group)}
        for metric in METRICS:
            a, b = np.asarray([[x[metric], y[metric]] for x, y in group]).T
            diff = b - a
            result[metric] = dict(baseline=float(a.mean()), fast=float(b.mean()), delta=float(diff.mean()),
                                  ci95=np.quantile(diff[indices].mean(axis=1), [.025, .975]).tolist())
        return result

    shared = [(a, b) for a, b in pairs if a['success'] and b['success']]
    wins = sum(b['success'] and not a['success'] for a, b in pairs)
    losses = sum(a['success'] and not b['success'] for a, b in pairs)
    return dict(success={'baseline': sum(a['success'] for a, b in pairs), 'fast': sum(b['success'] for a, b in pairs),
                         'wins': wins, 'losses': losses, 'p_exact_two_sided': exact_p(wins, losses)},
                all_pairs=report(pairs), both_success=report(shared),
                equal_attempts_both_success=report([(a,b) for a,b in shared if a['attempts'] == b['attempts']]),
                note='Simulated actuator work sampled each physics step; excludes electrical losses and idle draw.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('smoke', 'shard', 'summary'))
    parser.add_argument('--shard', type=int, choices=range(4))
    args = parser.parse_args()
    if args.mode == 'smoke':
        run_shard([SMOKE_SEED], OUT / 'smoke')
    elif args.mode == 'shard':
        if args.shard is None:
            parser.error('--shard is required')
        run_shard(SEEDS[args.shard::4], OUT / f'shard{args.shard}')
    else:
        result = summarize([r for i in range(4) for r in read_rows(OUT / f'shard{i}')])
        with (OUT / 'summary.json').open('x', encoding='utf8') as f:
            json.dump(result, f, indent=2, allow_nan=False)
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
