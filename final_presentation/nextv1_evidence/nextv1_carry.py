"""Geometry helpers for simulation-only horizontal carry prechecks."""


def intersects_xy(start, end, lo, hi, margin):
    """Test a segment against an expanded XY box, including endpoints."""
    enter, leave = 0.0, 1.0
    for i in range(2):
        delta = end[i] - start[i]
        lower, upper = lo[i] - margin, hi[i] + margin
        if abs(delta) < 1e-12:
            if not lower <= start[i] <= upper:
                return False
            continue
        t0, t1 = sorted(((lower - start[i]) / delta, (upper - start[i]) / delta))
        enter, leave = max(enter, t0), min(leave, t1)
        if enter > leave:
            return False
    return True


def carry_height(start, end, initial_height, offset_z, half_height, obstacles, *, margin=0.012):
    """Required wrist height for the carried payload, not for robot links."""
    height = initial_height
    for lo, hi in obstacles:
        if intersects_xy(start, end, lo, hi, margin):
            height = max(height, hi[2] + margin + half_height - offset_z)
    return height


def first_contact_loss(samples, consecutive=3):
    """Find sustained zero contact during lift/translation, not during release."""
    streak = 0
    for i, row in enumerate(samples):
        if row['stage'] in ('抬高避障', '搬运到分类区') and row['contacts'] == 0:
            streak += 1
            if streak == consecutive:
                return i - streak + 1
        else:
            streak = 0
    return None
