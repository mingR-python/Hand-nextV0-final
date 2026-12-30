"""Paired baseline versus hold-stability gate on fixed sorting layouts."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from nextv1_hold_stability import HoldStabilitySorter
from scripts import train_sorting_act as act
from scripts.sorting_pick_place import CHECKPOINT, Sorter, load_predictions
from scripts.train_sorting_bc_t import file_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', nargs='+', type=int, default=[211, 212, 213, 214, 215, 221])
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--layouts', type=Path, default=Path('outputs/layouts_plus_221.json'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error('use a positive repeat count and unique seeds')
    layouts = json.loads(args.layouts.read_text(encoding='utf-8'))
    layout_ids = {seed: int(layouts[str(seed)]) for seed in args.seeds}
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    env = act.make_env(device='cpu', task='sorting_shape_color')
    rows = []
    try:
        predictions = load_predictions(CHECKPOINT, env.device)
        for seed_index, seed in enumerate(args.seeds):
            for repeat in range(args.repeats):
                pair = {}
                modes = [('baseline', Sorter), ('hold_gate', HoldStabilitySorter)]
                if (seed_index + repeat) % 2:
                    modes.reverse()
                for mode, sorter_type in modes:
                    pair_seed = seed * 1000 + repeat
                    random.seed(pair_seed)
                    np.random.seed(pair_seed)
                    torch.manual_seed(pair_seed)
                    result = sorter_type(env, predictions, seed, layout_seed=layout_ids[seed]).run()
                    act.write_json(args.out / f'{seed}-{repeat}-{mode}.json', result)
                    opening = result['opening_marks']
                    pair[mode] = (opening['layout_seed'], opening['true_slots'], result['initial_positions_m'],
                                  result['target_centers_visual_m'])
                    row = dict(seed=seed, repeat=repeat, mode=mode, success=result['success'],
                               slot_order_ok=result['slot_order_ok'], steps=result['steps'],
                               placed=sum(r['placed'] and r['cycle_passed'] for r in result['final']),
                               attempts=len(result['attempts']),
                               gate_rejects=sum(bool(a.get('hold_stability_gate', {}).get('rejected'))
                                                for a in result['attempts']),
                               sag_values_m=[a['hold_stability_gate']['tail_sag_m'] for a in result['attempts']
                                             if 'hold_stability_gate' in a])
                    rows.append(row)
                    print(row, flush=True)
                if pair['baseline'] != pair['hold_gate'] or pair['baseline'][0] != layout_ids[seed]:
                    raise RuntimeError(f'Pair metadata differs: {seed=} {repeat=}')
        act.write_json(args.out / 'summary.json', {'checkpoint_sha256': file_hash(CHECKPOINT), 'rows': rows})
    finally:
        env.close()


if __name__ == '__main__':
    main()
