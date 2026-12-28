"""验证：把 BASE_CLEARANCE 提到 0.36，9 个物体还放得下吗？

═══════════════════════════════════════════════════════════════
问题
═══════════════════════════════════════════════════════════════

`probe_clearance.py` 测出：物体距基座 >= 0.36m 时成功率 100%，
而当前无下限时只有 77%。

但 `BASE_CLEARANCE = 0.19` 是「绕基座的禁止半径」。提到 0.36 后，
可放置面积会显著缩小 —— 9 个物体（每类 3 件）可能放不下，
导致采样失败或空场景。

本脚本直接测：
  · 在不同 BASE_CLEARANCE 下，能否成功采出 9 个物体
  · 采样成功率（多少次尝试才能成功一次）
  · 实际生成物体的位置分布
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts import train_sorting_act as act
import dexsuite.environments.single.sorting.layout as layout_mod


def try_build_env(clearance: float, seed: int) -> dict:
    """修改. layout.BASE_CLEARANCE 后尝试构建并重置环境。"""
    original = layout_mod.BASE_CLEARANCE
    layout_mod.BASE_CLEARANCE = clearance
    try:
        env = act.make_env(device="cpu", task="sorting_shape_color")
    except Exception as exc:
        layout_mod.BASE_CLEARANCE = original
        return {"ok": False, "error": f"构建失败: {type(exc).__name__}"}

    try:
        env.reset(seed=seed)
        positions = [e.get_pos().cpu().numpy() for e in env.objects]
        dists = [float(np.linalg.norm(p[:2])) for p in positions]
        return {
            "ok": True,
            "n_objects": len(positions),
            "min_dist": min(dists) if dists else 0.0,
            "max_dist": max(dists) if dists else 0.0,
            "mean_dist": float(np.mean(dists)) if dists else 0.0,
            "n_bad": sum(1 for d in dists if d < 0.34),
        }
    except Exception as exc:
        return {"ok": False, "error": f"重置失败: {type(exc).__name__}: {exc}"}
    finally:
        try:
            env.close()
        except Exception:
            pass
        layout_mod.BASE_CLEARANCE = original


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--base-seed", type=int, default=200000)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    print(f"\n{'='*78}")
    print("采样下限可行性：提到目标值后 9 个物体还放得下吗")
    print(f"{'='*78}")
    print(f"{'下限(m)':<10} {'成功/尝试':>12} {'最少物体':>10} {'最近距(m)':>12} {'坏区物体':>10}")
    print(f"{'-'*78}")

    report = {}
    for clearance in (0.19, 0.26, 0.30, 0.34, 0.36, 0.38, 0.40):
        results = []
        for i in range(args.seeds):
            r = try_build_env(clearance, args.base_seed + i)
            results.append(r)
        ok = [r for r in results if r.get("ok")]
        if not ok:
            err = results[0].get("error", "未知") if results else "未知"
            print(f"{clearance:<10.2f} {'0/'+str(len(results)):>12} {'—':>10} {'—':>12} {'—':>10}"
                  f"  {err}")
            report[clearance] = {"ok": 0, "n": len(results), "error": err}
            continue
        n_obj = [r["n_objects"] for r in ok]
        min_d = [r["min_dist"] for r in ok]
        bad = [r["n_bad"] for r in ok]
        print(f"{clearance:<10.2f} {len(ok):>5}/{len(results):<6} {min(n_obj):>10} "
              f"{min(min_d):>12.3f} {np.mean(bad):>10.1f}")
        report[clearance] = {
            "ok": len(ok), "n": len(results),
            "min_objects": min(n_obj), "min_dist": min(min_d),
            "mean_bad": float(np.mean(bad)),
        }

    print(f"{'='*78}\n")
    print("判读：")
    feasible = [c for c, r in report.items() if r.get("ok") == r.get("n")
                and r.get("min_objects", 0) >= 9]
    if feasible:
        print(f"  ✓ 这些下限可行（物体能全部采样出来）：{feasible}")
        best = max(feasible)
        print(f"  最高可行下限：{best:.2f} m")
    else:
        print("  ✗ 没有一个下限能让 9 个物体全部采样成功")
    print(f"{'='*78}\n")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
