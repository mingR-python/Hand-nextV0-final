"""离线比较开局外观指纹与真实恢复帧检测，评估纯视觉身份关联是否可行。

本脚本只读已有 npz 帧；仿真实体位姿仅用于离线评分，不进入建议的关联判据。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dexsuite.environments.single.sorting.grasp_expert import match_reference
from dexsuite.environments.single.sorting.perception import perceive_shape_shade
from scripts import train_sorting_act as act
from scripts.sorting_demo import CAMERA_NAME


def det_record(item):
    return {
        "class_id": int(item.class_id),
        "value": round(float(item.value), 2),
        "hue": round(float(item.hue), 2),
        "position_m": [round(float(v), 4) for v in item.position_m],
        "bbox_px": list(item.bbox_px),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout-seed", type=int, default=4208855053)
    parser.add_argument("--frames", type=Path, default=Path("outputs/recovery_actual_frames216"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output exists: {args.output}")

    device = "cpu"
    env = act.make_env(device=device, task="sorting_shape_color")
    try:
        obs, _ = env.reset(seed=args.layout_seed)
        camera = env.camera_sys.get_camera(CAMERA_NAME)
        frames = obs["cameras"][CAMERA_NAME]
        objects, _ = perceive_shape_shade(
            frames["rgb"].cpu().numpy(), frames["depth"].cpu().numpy(),
            camera.intrinsics, camera.extrinsics, near=camera.near, far=camera.far,
            table_z=env.table_z,
        )
        opening = []
        for item in objects:
            entity = match_reference(env, item)
            opening.append({
                "entity_id": None if entity is None else int(entity.idx),
                "true_class": None if entity is None else int(entity.idx // env.instances_per_class),
                "true_position_m": None if entity is None else entity.get_pos().cpu().tolist(),
                **det_record(item),
            })

        report = {"layout_seed": args.layout_seed, "opening": opening, "frames": []}
        for path in sorted(args.frames.glob("reveal-*.npz")):
            data = np.load(path)
            dets, _ = perceive_shape_shade(
                data["rgb"], data["depth"], data["intrinsics"], data["extrinsics"],
                near=float(data["near"]), far=float(data["far"]), table_z=float(data["table_z"]),
            )
            truth = []
            for entity_id, position in zip(data["entity_ids"].tolist(), data["positions_m"].tolist()):
                truth.append({"entity_id": int(entity_id), "position_m": position})
            scored = []
            for item in dets:
                distances = sorted(
                    (float(np.linalg.norm(np.asarray(item.position_m) - np.asarray(row["position_m"]))),
                     row["entity_id"])
                    for row in truth
                )
                scored.append({**det_record(item), "nearest_truth": distances[:2]})
            report["frames"].append({"file": path.name, "detections": scored})

        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
