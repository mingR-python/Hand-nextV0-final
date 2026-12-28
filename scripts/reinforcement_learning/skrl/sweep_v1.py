"""并行超参扫描：多个独立训练同时跑，找出最优配置。

单次训练本身是串行的（skrl SequentialTrainer + 单环境），
但可以用进程级并行同时跑多组超参——这正是 32 核机器的用法。

每组配置独立进程、独立输出目录、独立种子，互不干扰。

用法：
    python -m scripts.reinforcement_learning.skrl.sweep_v1 \
        --configs configs.json --workers 6 --timesteps 200000
"""

from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from pathlib import Path

# 默认扫描空间：围绕「如何让 PPO 学到避免推开物体」设计
DEFAULT_GRID = {
    "lr": [1e-4, 3e-4],
    "residual_scale": [0.5, 1.0],
    "frame_stack": [4, 8],
}


def build_configs(grid: dict) -> list[dict]:
    """笛卡尔积生成所有配置组合。"""
    keys = list(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))]


def run_one(task: dict) -> dict:
    """在独立进程里跑一组配置。"""
    index, config, timesteps, output_root, python = task
    out_dir = Path(output_root) / f"run{index:02d}_lr{config['lr']:g}_rs{config['residual_scale']:g}_fs{config['frame_stack']}"

    env_vars = os.environ.copy()
    env_vars.setdefault("PYOPENGL_PLATFORM", "egl")
    env_vars.setdefault("MESA_D3D12_DEFAULT_ADAPTER_NAME", "NVIDIA")
    env_vars["OMP_NUM_THREADS"] = "2"  # 限制每个进程的线程数，避免 8×32 线程争抢
    env_vars["MKL_NUM_THREADS"] = "2"

    cmd = [
        python, "-m", "scripts.reinforcement_learning.skrl.train_v1_ppo",
        "--timesteps", str(timesteps),
        "--rollouts", "1024",
        "--lr", str(config["lr"]),
        "--frame-stack", str(config["frame_stack"]),
        "--residual-scale", str(config["residual_scale"]),
        "--eval-episodes", "30",
        "--seed", str(index),
        "--output", str(out_dir),
    ]

    start = time.time()
    proc = subprocess.run(cmd, env=env_vars, capture_output=True, text=True)
    elapsed = time.time() - start

    if proc.returncode != 0:
        return {"index": index, "config": config, "error": proc.stderr[-2000:],
                "elapsed_s": elapsed}

    # 读 summary
    summary_path = out_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    return {
        "index": index, "config": config, "elapsed_s": elapsed,
        "bc_rate": summary.get("after_zero", {}).get("rate"),
        "policy_rate": summary.get("after_policy", {}).get("rate"),
        "delta": summary.get("delta_vs_bc"),
        "bc_push": summary.get("after_zero", {}).get("mean_push"),
        "policy_push": summary.get("after_policy", {}).get("mean_push"),
        "output": str(out_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", type=Path, default=None, help="JSON 配置文件；缺省用内置网格")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/rl/sweep"))
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args()

    grid = DEFAULT_GRID
    if args.configs:
        grid = json.loads(args.configs.read_text(encoding="utf-8"))
    configs = build_configs(grid)

    args.output_root.mkdir(parents=True, exist_ok=True)
    print(f"\n{'='*78}")
    print(f"超参扫描：{len(configs)} 组配置，{args.workers} 路并行，每组 {args.timesteps:,} 步")
    print(f"网格：{json.dumps(grid, ensure_ascii=False)}")
    print(f"{'='*78}\n", flush=True)

    tasks = [(i, cfg, args.timesteps, str(args.output_root), args.python)
             for i, cfg in enumerate(configs)]

    start = time.time()
    results = []
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=min(args.workers, len(tasks))) as pool:
        for result in pool.imap_unordered(run_one, tasks):
            results.append(result)
            done = len(results)
            if "error" in result:
                print(f"[{done}/{len(tasks)}] run{result['index']:02d} 失败 "
                      f"({result['elapsed_s']/60:.1f}min)", flush=True)
            else:
                print(f"[{done}/{len(tasks)}] run{result['index']:02d} "
                      f"BC={result['bc_rate']:.0%} → PPO={result['policy_rate']:.0%} "
                      f"({result['delta']:+.0%})  {result['elapsed_s']/60:.1f}min", flush=True)

    elapsed = time.time() - start

    print(f"\n{'='*78}")
    print(f"扫描完成（墙钟 {elapsed/60:.1f} 分钟）")
    print(f"{'='*78}")
    print(f"{'run':>4} {'lr':>8} {'残差':>6} {'帧数':>5} {'BC':>6} {'PPO':>6} {'增益':>7} "
          f"{'BC推开':>8} {'PPO推开':>8}")
    print(f"{'-'*78}")
    valid = [r for r in results if "error" not in r and r.get("delta") is not None]
    for r in sorted(valid, key=lambda x: -(x["delta"] or 0)):
        cfg = r["config"]
        print(f"{r['index']:>4} {cfg['lr']:>8g} {cfg['residual_scale']:>6g} "
              f"{cfg['frame_stack']:>5} {r['bc_rate']:>5.0%} {r['policy_rate']:>5.0%} "
              f"{r['delta']:>+7.1%} {r['bc_push']*1000:>7.1f}mm {r['policy_push']*1000:>7.1f}mm")
    errors = [r for r in results if "error" in r]
    if errors:
        print(f"\n失败 {len(errors)} 组：")
        for r in errors:
            print(f"  run{r['index']:02d}: {r['error'][-300:]}")

    out = args.output_root / "sweep_summary.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n结果已保存：{out}")
    print(f"{'='*78}\n")


if __name__ == "__main__":
    main()
