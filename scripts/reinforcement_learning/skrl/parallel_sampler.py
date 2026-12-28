"""多进程并行采样：绕开 sorting 环境 n_envs==1 的限制。

`environment.py:57` 硬性要求 `sim.n_envs == 1`，所以 skrl 的向量化环境用不了。
但每个 worker 独立跑一个单环境进程，在操作系统层面就能并行。

实测单回合 0.95s（CPU）。32 核机器上开 8 个 worker 可把
200k 步（≈1600 回合）从 28 分钟压到 4 分钟左右。

用法：
    python -m scripts.reinforcement_learning.skrl.parallel_sampler --workers 8 --episodes 200
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np


def _worker(args_tuple) -> dict:
    """单个 worker：跑若干零残差回合，返回统计。"""
    worker_id, episodes, base_seed, residual_scale = args_tuple

    # 每个 worker 必须在自己进程里设置环境
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ.setdefault("MESA_D3D12_DEFAULT_ADAPTER_NAME", "NVIDIA")

    import torch
    torch.set_num_threads(1)  # 避免多进程争抢线程

    from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv

    env = ResidualGraspEnv(device="cpu", task="sorting_shape_color",
                           use_robust_ik=True, frame_stack=4)
    rows = []
    try:
        for index in range(episodes):
            seed = base_seed + worker_id * 10000 + index
            env._forced_seed = seed
            env.reset()
            done, info, steps, total = False, {}, 0, 0.0
            while not done:
                action = np.zeros(22, dtype=np.float32)
                _o, reward, term, trunc, info = env.step(action)
                total += float(reward)
                done = bool(term) or bool(trunc)
                steps += 1
            rows.append({
                "worker": worker_id, "seed": seed,
                "success": bool(info.get("success")),
                "return": total, "steps": steps,
                "max_push": float(info.get("max_push_m", 0.0)),
                "class_id": int(info.get("class_id", -1)),
            })
    finally:
        env.close()
    return {"worker": worker_id, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--episodes", type=int, default=25, help="每个 worker 的回合数")
    parser.add_argument("--base-seed", type=int, default=5000)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    total_episodes = args.workers * args.episodes
    print(f"\n{'='*70}")
    print(f"并行采样：{args.workers} worker × {args.episodes} 回合 = {total_episodes} 回合")
    print(f"{'='*70}\n", flush=True)

    start = time.time()
    # 用 spawn 避免 Genesis/CUDA 在多进程 fork 下出问题
    ctx = mp.get_context("spawn")
    tasks = [(w, args.episodes, args.base_seed, 0.0) for w in range(args.workers)]

    all_rows = []
    with ctx.Pool(processes=args.workers) as pool:
        for result in pool.imap_unordered(_worker, tasks):
            rows = result["rows"]
            ok = sum(r["success"] for r in rows)
            print(f"  worker {result['worker']:>2}: {ok}/{len(rows)} 成功 "
                  f"(耗时累计 {time.time()-start:.0f}s)", flush=True)
            all_rows.extend(rows)

    elapsed = time.time() - start
    n = len(all_rows)
    ok = sum(r["success"] for r in all_rows)
    print(f"\n{'-'*70}")
    print(f"合计 {ok}/{n} 成功 ({ok/n:.0%})")
    print(f"墙钟耗时 {elapsed:.1f}s  →  {elapsed/n*1000:.0f} ms/回合  "
          f"(串行基准约 950 ms/回合，加速 {950/(elapsed/n*1000):.1f}×)")
    print(f"{'='*70}\n")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(all_rows, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
