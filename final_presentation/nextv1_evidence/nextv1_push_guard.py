"""NextV1 simulation experiment: stop a grasp after excessive XY displacement."""
from __future__ import annotations

import math
from itertools import groupby

from scripts.sorting_pick_place import Sorter

WATCHED = ('下降', '闭合')
PUSH_THRESHOLD_M = 0.045


def crossed_threshold(stage, start_xy, current_xy):
    return stage in WATCHED and math.dist(start_xy, current_xy) >= PUSH_THRESHOLD_M


class PushGuardSorter(Sorter):
    def attempt(self, detection, entity, place, slot, previous_failures, visible=frozenset()):
        self._guard_hit = None
        result = super().attempt(detection, entity, place, slot, previous_failures, visible)
        if self._guard_hit is not None:
            result['push_guard'] = self._guard_hit
            result['reason'] = '下降或闭合时目标水平位移超限，提前中止抓取'
        return result

    def execute(self, planned, class_id, slot, *, entity=None, color_id=None):
        # Uses simulator object position; this is not a real-robot feedback interface.
        if entity is None or not any(cmd.stage in WATCHED for cmd, _ in planned):
            return super().execute(planned, class_id, slot, entity=entity, color_id=color_id)
        start_xy = entity.get_pos().flatten()[:2].cpu().tolist()
        samples = []
        execute = super().execute
        for stage, group in groupby(planned, key=lambda row: row[0].stage):
            if stage not in WATCHED:
                samples.extend(execute(list(group), class_id, slot, entity=entity, color_id=color_id))
                continue
            for command in group:
                samples.extend(execute([command], class_id, slot, entity=entity, color_id=color_id))
                xy = samples[-1]['position_m'][:2]
                if crossed_threshold(stage, start_xy, xy):
                    self._guard_hit = {'stage': stage, 'steps': self.steps,
                                       'xy_displacement_m': math.dist(start_xy, xy),
                                       'threshold_m': PUSH_THRESHOLD_M}
                    # No lift/hold has been executed; the parent handles failure recovery.
                    break
            else:
                continue
            break
        return samples
