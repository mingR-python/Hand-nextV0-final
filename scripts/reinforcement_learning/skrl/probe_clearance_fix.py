"""Q2：把采样净空 BASE_CLEARANCE 调大，可行性如何、代价是什么。

═══════════════════════════════════════════════════════════════
为什么不能直接改 layout.py
═══════════════════════════════════════════════════════════════
`layout.py` 的 `BASE_CLEARANCE` 是模块级常量，被两个采样函数以**模块全局变量**
的方式读取（不是默认参数）：

    sample_shape_color_objects:  if np.linalg.norm(xy - area.center) < BASE_CLEARANCE + footprint
    sample_objects:              if np.linalg.norm(xy - area.center) < BASE_CLEARANCE + spec.footprint

函数体里对 `BASE_CLEARANCE` 做的是全局名查找，所以 **monkeypatch 模块属性有效**，
且不需要重建环境 —— 每次 reset 都会重新走采样函数。
这一点本脚本会在设置后立即断言验证（读回模块属性的值）。

═══════════════════════════════════════════════════════════════
重要：净空是对「物体中心到基座」生效，但 BC-T 命令点还更近
═══════════════════════════════════════════════════════════════
`_probe_tcp_frame.py` 实测：BC-T 闭合时命令的是 attachment 连杆，
相对物体中心有**固定世界方向**的偏移 (-58, -34) mm，导致命令点到基座的距离
平均比物体中心近 49mm（40 回合里 39 回合更近）。

所以 BASE_CLEARANCE = 0.30 只能保证物体中心 >= 0.30m，
命令点仍可能到 0.23m 左右。真正要保证的是**命令点半径**，
本脚本因此同时统计两个量。

═══════════════════════════════════════════════════════════════
测量项
═══════════════════════════════════════════════════════════════
  · 每种净空下「坏区（物体 <0.34m 或 命令点 <0.30m）占比」
  · 是否仍能放下 9 件（3 形状 × 3 件）
  · 采样失败次数（RuntimeError 会被抓住，不中断扫描）
  · 单次 reset 耗时
  · 物体分布到基座距离的 min/中位/max

用法：
  python -m scripts.reinforcement_learning.skrl.probe_clearance_fix \
      --levels 0.19,0.26,0.30,0.34 --scenes 40 \
      --output outputs/rl/q2_clearance.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from dexsuite.environments.single.sorting import layout
from scripts import train_sorting_act as act
from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv

BAD_ZONE_OBJ_M = 0.34  # 物体中心 <0.34m 视为坏区（前序 120 次抓取的拐点）
BAD_ZONE_CMD_M = 0.30  # 命令点 <0.30m 视为坏区（命令点比物体中心平均近 49mm）
CLOSE_IDX = [i for i, (p, _) in enumerate(act.SCHEDULE) if p == 2][-1]  # 闭合末步


def measure_level(env, level: float, scenes: int, base_seed: int) -> dict:
    """把 BASE_CLEARANCE 设成 level，跑 scenes 个布局，统计分布与失败。"""
    original = layout.BASE_CLEARANCE
    layout.BASE_CLEARANCE = level
    # 断言补丁生效：读回模块属性（采样函数按全局名查找，故必然生效）
    assert layout.BASE_CLEARANCE == level, "monkeypatch 未生效"
    patched = float(layout.BASE_CLEARANCE)

    obj_d: list[float] = []  # 每件物体到基座距离
    cmd_d: list[float] = []  # 每件物体对应命令点到基座距离
    per_scene_min_obj: list[float] = []
    per_scene_min_cmd: list[float] = []
    failures = 0
    short_objects = 0  # 物体数不足 9 的场景数
    times: list[float] = []
    try:
        for index in range(scenes):
            seed = base_seed + index
            started = time.perf_counter()
            try:
                env.episode_count = index % 3
                env._forced_seed = seed
                env.reset()
            except RuntimeError:
                failures += 1
                times.append(time.perf_counter() - started)
                continue
            elapsed = time.perf_counter() - started
            times.append(elapsed)

            positions = np.stack([e.get_pos().cpu().numpy() for e in env.env.objects])
            if len(positions) != 9:
                short_objects += 1
            d = np.linalg.norm(positions[:, :2], axis=1)
            obj_d.extend(d.tolist())
            per_scene_min_obj.append(float(d.min()))

            # 命令点 = 物体 + BC-T 固定偏移（与类别相关，取自本回合 base_wrist）
            offset = env.base_wrist[CLOSE_IDX].cpu().numpy() - env.origin.cpu().numpy()
            cmds = positions[:, :2] + offset[:2]
            cd = np.linalg.norm(cmds, axis=1)
            cmd_d.extend(cd.tolist())
            per_scene_min_cmd.append(float(cd.min()))
    finally:
        layout.BASE_CLEARANCE = original
        assert layout.BASE_CLEARANCE == original, "还原失败"

    obj_d_arr = np.asarray(obj_d)
    cmd_d_arr = np.asarray(cmd_d)
    return {
        "level": level,
        "patched_value": patched,
        "scenes_attempted": scenes,
        "scenes_ok": scenes - failures,
        "failures": failures,
        "short_object_scenes": short_objects,
        "n_objects": int(obj_d_arr.size),
        "obj_min": float(obj_d_arr.min()) if obj_d_arr.size else float("nan"),
        "obj_median": float(np.median(obj_d_arr)) if obj_d_arr.size else float("nan"),
        "obj_max": float(obj_d_arr.max()) if obj_d_arr.size else float("nan"),
        "obj_bad_frac": float((obj_d_arr < BAD_ZONE_OBJ_M).mean()) if obj_d_arr.size else float("nan"),
        "cmd_min": float(cmd_d_arr.min()) if cmd_d_arr.size else float("nan"),
        "cmd_median": float(np.median(cmd_d_arr)) if cmd_d_arr.size else float("nan"),
        "cmd_bad_frac": float((cmd_d_arr < BAD_ZONE_CMD_M).mean()) if cmd_d_arr.size else float("nan"),
        "scene_min_obj_mean": float(np.mean(per_scene_min_obj)) if per_scene_min_obj else float("nan"),
        "scene_min_cmd_mean": float(np.mean(per_scene_min_cmd)) if per_scene_min_cmd else float("nan"),
        "scene_min_cmd_worst": float(np.min(per_scene_min_cmd)) if per_scene_min_cmd else float("nan"),
        "reset_ms_mean": float(np.mean(times) * 1000) if times else float("nan"),
        "obj_dists": [round(float(v), 5) for v in obj_d],
        "cmd_dists": [round(float(v), 5) for v in cmd_d],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--levels", default="0.19,0.26,0.30,0.34",
                        help="逗号分隔的 BASE_CLEARANCE 取值")
    parser.add_argument("--scenes", type=int, default=40)
    parser.add_argument("--base-seed", type=int, default=400000)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    levels = [float(v) for v in args.levels.split(",") if v.strip()]

    env = ResidualGraspEnv(device="cpu", task="sorting_shape_color", use_robust_ik=True)
    results = []
    try:
        print(f"\n当前 layout.BASE_CLEARANCE = {layout.BASE_CLEARANCE}")
        for level in levels:
            print(f"测量 BASE_CLEARANCE = {level:.2f} ...", flush=True)
            results.append(measure_level(env, level, args.scenes, args.base_seed))
    finally:
        env.close()

    print(f"\n{'='*104}")
    print(f"Q2 采样净空影响（每档 {args.scenes} 个布局，{args.scenes*9} 件物体）")
    print(f"坏区定义：物体中心 < {BAD_ZONE_OBJ_M:.2f}m 或 命令点 < {BAD_ZONE_CMD_M:.2f}m")
    print(f"{'='*104}")
    print(f"{'净空':>7}{'采样失败':>10}{'坏区(物体)':>12}{'坏区(命令)':>12}"
          f"{'物体min':>10}{'物体中位':>10}{'命令min':>10}{'命令中位':>10}"
          f"{'reset ms':>10}")
    print(f"{'-'*104}")
    for r in results:
        print(f"{r['level']:>7.2f}{r['failures']:>10}{r['obj_bad_frac']:>11.0%}"
              f"{r['cmd_bad_frac']:>12.0%}{r['obj_min']:>10.3f}{r['obj_median']:>10.3f}"
              f"{r['cmd_min']:>10.3f}{r['cmd_median']:>10.3f}{r['reset_ms_mean']:>10.0f}")

    print(f"\n{'-'*104}")
    print("每场景最差一件（决定该场景是否能成功）")
    print(f"{'-'*104}")
    print(f"{'净空':>7}{'场景最差物体(均值)':>20}{'场景最差命令(均值)':>20}"
          f"{'场景最差命令(最坏)':>20}{'物体数不足场景':>16}")
    for r in results:
        print(f"{r['level']:>7.2f}{r['scene_min_obj_mean']:>20.3f}"
              f"{r['scene_min_cmd_mean']:>20.3f}{r['scene_min_cmd_worst']:>20.3f}"
              f"{r['short_object_scenes']:>16}")

    print(f"\n{'='*104}")
    print("判读要点")
    print(f"{'='*104}")
    any_fail = [r for r in results if r["failures"] > 0]
    if any_fail:
        first = min(any_fail, key=lambda r: r["level"])
        print(f"  ✗ 净空 {first['level']:.2f}m 起开始出现采样失败："
              f"{first['failures']}/{first['scenes_attempted']} 个场景放不下 9 件")
    else:
        print(f"  ✓ 所有测过的净空都能稳定放下 9 件，无采样失败")
    base = next((r for r in results if abs(r["level"] - 0.19) < 1e-9), results[0])
    for r in results:
        if r is base:
            continue
        print(f"  净空 {r['level']:.2f}m：物体坏区 {base['obj_bad_frac']:.0%} → "
              f"{r['obj_bad_frac']:.0%}，命令点坏区 {base['cmd_bad_frac']:.0%} → "
              f"{r['cmd_bad_frac']:.0%}，reset 耗时 "
              f"{base['reset_ms_mean']:.0f}→{r['reset_ms_mean']:.0f} ms")
    print(f"{'='*104}\n")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(
            {"levels": results, "bad_zone_obj": BAD_ZONE_OBJ_M,
             "bad_zone_cmd": BAD_ZONE_CMD_M, "scenes": args.scenes,
             "base_seed": args.base_seed},
            indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
