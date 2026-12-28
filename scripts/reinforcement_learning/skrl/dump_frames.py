"""导出相机帧与检测结果，用于判断运动时视觉为何失效。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from scripts import train_sorting_act as act
from dexsuite.environments.single.sorting.grasp_expert import rank_detections
from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv

STEPS = (0, 10, 20, 30, 40, 50, 60, 70, 72)


def run(output: Path, seed: int) -> None:
    output.mkdir(parents=True, exist_ok=True)
    env = ResidualGraspEnv(device="cpu", task="sorting_shape_color")
    env._forced_seed = seed
    env.reset()
    truth_initial = env.entity.get_pos().cpu().numpy().copy()

    for step in range(75):
        if step in STEPS:
            obs = env.env._make_obs(render_cameras=True)
            frames = obs["cameras"][act.CAMERA_NAME]
            rgb = frames["rgb"].cpu().numpy()
            depth = frames["depth"].cpu().numpy()
            Image.fromarray(rgb).save(output / f"step{step:03d}_rgb.png")

            # 深度可视化（归一化）
            d = depth.copy()
            finite = np.isfinite(d)
            if finite.any():
                lo, hi = d[finite].min(), d[finite].max()
                d = np.where(finite, (d - lo) / max(hi - lo, 1e-6), 0)
            Image.fromarray((d * 255).astype(np.uint8)).save(output / f"step{step:03d}_depth.png")

            try:
                _rgb, (objects, _t) = act._detect(
                    obs, env.camera, shape_color=env.shape_color, table_z=env.env.table_z,
                )
                truth = env.entity.get_pos().cpu().numpy()
                lines = [f"step={step}  truth={np.round(truth, 4).tolist()}",
                         f"initial={np.round(truth_initial, 4).tolist()}",
                         f"detections={len(objects)}"]
                for i, det in enumerate(objects):
                    err = np.linalg.norm(np.asarray(det.position_m)[:2] - truth[:2])
                    lines.append(f"  det{i}: cls={det.class_id} pos={np.round(np.asarray(det.position_m),4).tolist()} "
                                 f"err_vs_truth={err*1000:.0f}mm bbox={det.bbox_px} v={getattr(det,'value',None)}")
                (output / f"step{step:03d}_detect.txt").write_text("\n".join(lines), encoding="utf-8")
                print(f"step {step}: {len(objects)} detections, truth={np.round(truth,3).tolist()}", flush=True)
            except Exception as exc:
                print(f"step {step}: detect failed {type(exc).__name__}: {exc}", flush=True)
        _o, _r, term, trunc, _i = env.step(np.zeros(22, dtype=np.float32))
        if term or trunc:
            break
    env.close()
    print(f"saved frames to {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/rl/frames"))
    parser.add_argument("--seed", type=int, default=1000)
    args = parser.parse_args()
    run(args.output, args.seed)


if __name__ == "__main__":
    main()
