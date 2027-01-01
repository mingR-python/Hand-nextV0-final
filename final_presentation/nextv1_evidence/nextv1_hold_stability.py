"""Experimental hold-stability gate before transport; leaves Sorter unchanged."""
from __future__ import annotations

from statistics import fmean

from scripts.sorting_pick_place import HOLD_STEPS, Sorter

TAIL_POINTS = HOLD_STEPS
EDGE_POINTS = 3
MAX_TAIL_SAG_M = 0.002


def tail_sag_m(heights_m):
    """Return early-minus-late mean height in the hold tail, in metres."""
    if len(heights_m) < TAIL_POINTS:
        raise ValueError(f"need at least {TAIL_POINTS} hold heights")
    tail = heights_m[-TAIL_POINTS:]
    return fmean(tail[:EDGE_POINTS]) - fmean(tail[-EDGE_POINTS:])


class HoldStabilitySorter(Sorter):
    """Require the object to remain vertically stable before transport."""

    def transport_gate(self, grasp):
        heights = [row["position_m"][2] for row in grasp[-TAIL_POINTS:]]
        sag = tail_sag_m(heights)
        self._hold_gate = {"tail_sag_m": sag, "threshold_m": MAX_TAIL_SAG_M,
                           "rejected": sag > MAX_TAIL_SAG_M}
        if sag > MAX_TAIL_SAG_M:
            return "保持阶段末端持续下滑，未进入搬运"
        return None

    def attempt(self, detection, entity, place, slot, previous_failures, visible=frozenset()):
        self._hold_gate = None
        result = super().attempt(detection, entity, place, slot, previous_failures, visible)
        if self._hold_gate is not None:
            result["hold_stability_gate"] = self._hold_gate
        return result
