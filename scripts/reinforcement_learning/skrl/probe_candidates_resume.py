"""断点续跑：已完成的 layout 直接复制旧行，只补跑缺失 layout。

probe_candidates_v2 只要单个 trial 触发 Genesis 约束 NaN 就会整批异常退出。
这里把「已落盘的行」当成既成事实（它们本来就是逐行 flush 的），
只对缺失的 seed 重跑，并把结果合并成新的完整目录。
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from .probe_candidates_v2 import TRIALS, fingerprint, same_fingerprint
from .residual_grasp_env import ResidualGraspEnv


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--layouts", type=int, default=100)
    p.add_argument("--base-seed", type=int, default=500000)
    p.add_argument("--resume", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    done = [json.loads(line) for line in (args.resume / "rows.jsonl").read_text().splitlines() if line]
    have = {row["seed"]: row for row in done}
    # resume 行缺 physics_error 字段：补成 None，保持 schema 一致
    for row in have.values():
        for name, _ in TRIALS:
            row[name].setdefault("physics_error", None)
        row.setdefault("identity_ok", True)
    need = [args.base_seed + i for i in range(args.layouts) if args.base_seed + i not in have]
    print(f"resume: {len(have)} cached, {len(need)} missing", flush=True)

    torch.set_num_threads(1)
    env = ResidualGraspEnv(device="cpu", task="sorting_shape_color")
    rows, bad = list(have.values()), []
    try:
        with (args.output / "rows.jsonl").open("x", buffering=1) as log:
            for seed in need:
                i = seed - args.base_seed
                order = list(TRIALS)
                random.Random(seed * 7919 + 13).shuffle(order)
                trials, prints = {}, {}
                for name, yaw in order:
                    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
                    env.episode_count = i % 3
                    env.yaw_deg = yaw
                    env.reset(seed=seed)
                    prints[name] = fingerprint(env)
                    zero = np.zeros(env.action_space.shape, dtype=np.float32)
                    ik_fail, physics = 0, None
                    info = {"success": False, "max_push_m": 0.0, "finger_travel": 0.0}
                    try:
                        while True:
                            _, _, term, trunc, info = env.step(zero)
                            ik_fail += int(not info["ik_ok"])
                            if bool(term) or bool(trunc):
                                break
                    except Exception as exc:
                        physics = f"{type(exc).__name__}: {exc}".split("\n")[0][:160]
                    trials[name] = {"success": bool(info["success"]) and physics is None,
                                    "physics_error": physics, "steps": int(env.step_idx),
                                    "max_push_m": float(info["max_push_m"]),
                                    "ik_failures": int(ik_fail),
                                    "finger_travel": float(info["finger_travel"])}
                ref = prints["base"]
                ok = all(same_fingerprint(ref, prints[n]) for n, _ in TRIALS)
                row = {"seed": seed, "class_id": int(ref["class_id"]), "entity_id": int(ref["entity_id"]),
                       "positions": ref["positions"], "object_slots": ref["object_slots"],
                       "detection": ref["detection"],
                       "close_wrist": {n: prints[n]["close_wrist"] for n, _ in TRIALS},
                       "identity_ok": bool(ok), **trials}
                print(json.dumps(row, allow_nan=False), file=log)
                (rows if ok else bad).append(row)
                print(f"[resume {seed}] done, total {len(rows)}", flush=True)
    finally:
        env.close()

    rows.sort(key=lambda r: r["seed"])
    (args.output / "rows.jsonl").write_text(
        "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))


if __name__ == "__main__":
    main()
