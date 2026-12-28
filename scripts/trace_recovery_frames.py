"""Record actual recovery frames and target displacement without changing sorter decisions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts import train_sorting_act as act
from scripts.sorting_pick_place import Sorter, load_predictions


class TracedSorter(Sorter):
    def __init__(self, *args, output, target_id, **kwargs):
        self.trace_output = output
        self.target_id = target_id
        self.capture_next_detection = False
        super().__init__(*args, **kwargs)
        self.target = self.entities[target_id]

    def reveal(self):
        clear_ok = super().reveal()
        self.capture_next_detection = True
        return clear_ok

    def detect(self, hue_hint=None):
        objects, zones = super().detect(hue_hint=hue_hint)
        if self.capture_next_detection:
            self.capture_next_detection = False
            cam = self.camera
            frames = self.obs['cameras'][act.CAMERA_NAME]
            np.savez_compressed(
                self.trace_output / f'reveal-{self.steps}.npz',
                rgb=frames['rgb'].cpu().numpy(), depth=frames['depth'].cpu().numpy(),
                intrinsics=cam.intrinsics, extrinsics=cam.extrinsics,
                table_z=self.env.table_z, near=cam.near, far=cam.far,
                entity_ids=[e.idx for e in self.env.objects],
                positions_m=[e.get_pos().cpu().tolist() for e in self.env.objects],
                quats_wxyz=[e.get_quat().cpu().tolist() for e in self.env.objects],
            )
        return objects, zones

    def attempt(self, detection, entity, place, slot, previous_failures, visible=frozenset()):
        step = self.steps
        before = self.target.get_pos().cpu().tolist()
        result = super().attempt(detection, entity, place, slot, previous_failures, visible)
        with (self.trace_output / 'target-motion.jsonl').open('a', encoding='utf8') as stream:
            stream.write(json.dumps(dict(attempt_entity=entity.idx, start_step=step,
                                        end_step=self.steps, before_m=before,
                                        after_m=self.target.get_pos().cpu().tolist())) + '\n')
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    env = act.make_env(device='cpu', task='sorting_shape_color')
    try:
        sorter = TracedSorter(env, load_predictions(args.checkpoint, env.device), 216,
                              layout_seed=4208855053, recovery=True,
                              output=args.output, target_id=13)
        result = sorter.run()
        act.write_json(args.output / 'seed-216.json', result)
    finally:
        env.close()


if __name__ == '__main__':
    main()
