"""配对审计：同 layout_seed / 同初始坐标 / 同目标任务，逐场景比较两路结果。

只报告审计通过的结果。审计项：
  layout_seed, initial_positions_m, opening targets, opening true_slots,
  slot_order_ok 存在性，以及 checkpoint SHA 与 seeds 一致性。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def same(a, b) -> bool:
    return bool(np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float),
                            rtol=0.0, atol=1e-5))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--modes", nargs="+", default=["bc", "rule"])
    p.add_argument("--canonical", type=Path, default=Path("outputs/canonical_layouts.json"))
    args = p.parse_args()
    modes = args.modes
    canonical = read(args.canonical)
    summaries = {m: read(args.root / m / "summary.json") for m in modes}

    base = summaries[modes[0]]
    for key in ("checkpoint_sha256", "control_hz", "seeds", "sim_device"):
        for m in modes[1:]:
            if summaries[m][key] != base[key]:
                raise SystemExit(f"审计失败：{m} 的 {key} 与 {modes[0]} 不同")
    if base.get("layout_seeds") != {k: int(v) for k, v in canonical.items()}:
        raise SystemExit("审计失败：summary 的 layout_seeds 与 canonical_layouts.json 不一致")

    report, fails = {}, []
    for seed in base["seeds"]:
        rows = {m: read(args.root / m / f"seed-{seed}.json") for m in modes}
        ref = rows[modes[0]]
        opening_ref = ref["opening_marks"]
        if opening_ref["layout_seed"] != int(canonical[str(seed)]):
            fails.append((seed, "layout_seed", opening_ref["layout_seed"], canonical[str(seed)]))
        if len(opening_ref["layout_samples"]) != 1:
            fails.append((seed, "layout_samples", len(opening_ref["layout_samples"]), 1))
        if len(ref["initial_positions_m"]) != 9 or len(opening_ref["objects"]) != 9:
            fails.append((seed, "object_count", len(ref["initial_positions_m"]), 9))
        if len(opening_ref["targets"]) != 9:
            fails.append((seed, "target_count", len(opening_ref["targets"]), 9))
        for m in modes[1:]:
            cur = rows[m]["opening_marks"]
            for key in ("layout_seed", "true_slots"):
                if cur[key] != opening_ref[key]:
                    fails.append((seed, f"{m}:{key}", cur[key], opening_ref[key]))
            if not same(cur["targets"][0]["position_m"], opening_ref["targets"][0]["position_m"]):
                pass
            if [t["position_m"] for t in cur["targets"]] != [t["position_m"] for t in opening_ref["targets"]]:
                fails.append((seed, f"{m}:targets", "diff", "same"))
            if not same(rows[m]["initial_positions_m"], ref["initial_positions_m"]):
                fails.append((seed, f"{m}:initial_positions", "diff", "same"))
            if [o["label"] for o in cur["objects"]] != [o["label"] for o in opening_ref["objects"]]:
                fails.append((seed, f"{m}:object_labels", "diff", "same"))
        report[seed] = {
            m: {
                "success": bool(rows[m]["success"]),
                "placements": sum(1 for x in rows[m]["final"] if x["cycle_passed"] and x["placed"]),
                "slot_order_ok": bool(rows[m]["slot_order_ok"]),
                "steps": rows[m]["steps"],
                "attempts": len(rows[m]["attempts"]),
                "cached_attempts": sum(1 for a in rows[m]["attempts"] if a.get("source_from_cache")),
                "yaw_used": [a.get("wrist_yaw_deg") for a in rows[m]["attempts"]],
                "recovery": rows[m].get("recovery_audit"),
                "reason": rows[m].get("reason"),
            } for m in modes
        }

    print(f"审计：{len(fails)} 项不符")
    for f in fails:
        print("  FAIL", f)
    print()
    for seed, row in report.items():
        print(seed, {m: {k: row[m][k] for k in ("success", "placements", "slot_order_ok",
                                                "steps", "attempts", "cached_attempts")}
                     for m in modes})
    print()
    for m in modes:
        agg = {k: sum(row[m][k] for row in report.values())
               for k in ("success", "placements", "steps", "attempts", "cached_attempts")}
        agg["slot_order_ok"] = sum(bool(row[m]["slot_order_ok"]) for row in report.values())
        agg["success_ids"] = [s for s, row in report.items() if row[m]["success"]]
        print(m, agg)
    out = {"failures": [list(f) for f in fails], "per_seed": report}
    (args.root / "paired_audit.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    if fails:
        sys.exit(2)


if __name__ == "__main__":
    main()
