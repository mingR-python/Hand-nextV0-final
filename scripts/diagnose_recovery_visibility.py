"""固定布局下诊断被推动物体为何未被 RGB-D 感知重新发现。"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
from scripts import train_sorting_act as act
from scripts.sorting_demo import CAMERA_NAME
from dexsuite.environments.single.sorting.perception import perceive_shape_shade


def project(camera, xyz):
    p = np.asarray(xyz, dtype=float)
    q = camera.extrinsics[:3, :3] @ p + camera.extrinsics[:3, 3]
    uvw = camera.intrinsics @ q
    return [float(uvw[0] / uvw[2]), float(uvw[1] / uvw[2]), float(q[2])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=4208855053)
    ap.add_argument('--entity', type=int, default=13)
    ap.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    ap.add_argument('--moved-xyz', nargs=3, type=float, help='Synthetic position-only replay; not a reproduction of the actual collision')
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        ap.error(f'output already exists: {args.output}')
    env = act.make_env(device=args.device, task='sorting_shape_color')
    try:
        obs, _ = env.reset(seed=args.seed)
        cam = env.camera_sys.get_camera(CAMERA_NAME)
        ent = next((entity for entity in env.objects if entity.idx == args.entity), None)
        if ent is None:
            raise ValueError(f'unknown simulator entity ID: {args.entity}')
        opening_pos = ent.get_pos().cpu().numpy().tolist()
        if args.moved_xyz is not None:
            pos_tensor = ent.get_pos().new_tensor(args.moved_xyz)
            ent.set_pos(pos_tensor)
            obs['cameras'] = env.camera_sys.render_all()
        frames = obs['cameras'][CAMERA_NAME]
        rgb = frames['rgb'].cpu().numpy()
        depth = frames['depth'].cpu().numpy()
        pos = ent.get_pos().cpu().numpy().tolist()
        intr = cam.intrinsics
        ext = cam.extrinsics
        objects, _ = perceive_shape_shade(rgb, depth.cpu().numpy() if hasattr(depth, 'cpu') else depth,
                                           intr, ext, near=cam.near, far=cam.far, table_z=env.table_z)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        world = ((np.stack(np.mgrid[0:depth.shape[0], 0:depth.shape[1]], axis=-1)[..., ::-1].astype(float) + .5))
        pix = np.concatenate([world, np.ones((*world.shape[:2], 1))], axis=-1)
        invk = np.linalg.inv(intr)
        cp = (pix[..., :3] @ invk.T) * depth[..., None]
        wf = np.linalg.inv(ext)
        xyz = cp @ wf[:3, :3].T + wf[:3, 3]
        report = {'seed': args.seed, 'entity': args.entity, 'opening_entity_pos_m': opening_pos,
                  'entity_pos_m': pos,
                  'entity_pixel_projection': project(cam, pos), 'table_z': float(env.table_z),
                  'camera_res': list(cam.res), 'depth_at_projected': None,
                  'stock_detections': [{'class_id': int(x.class_id), 'position_m': x.position_m,
                                       'bbox_px': list(x.bbox_px), 'value': float(x.value)} for x in objects]}
        u, v = project(cam, pos)[:2]
        ui, vi = int(round(u)), int(round(v))
        if 0 <= vi < depth.shape[0] and 0 <= ui < depth.shape[1]:
            report['depth_at_projected'] = float(depth[vi, ui])
        # Raw component census at progressively permissive thresholds, preserving edge/area reasons.
        for lo in (0.008, 0.004, 0.0):
            band = np.isfinite(depth) & (xyz[..., 2] > env.table_z + lo) & (xyz[..., 2] < env.table_z + .12)
            mask = (band & (hsv[..., 1] > 50) & (hsv[..., 2] > 30)).astype(np.uint8)
            n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
            comps=[]
            for lab in range(1,n):
                x,y,w,h,a = [int(z) for z in stats[lab]]
                if a < 10: continue
                rows, cols = np.nonzero(labels == lab)
                comps.append({'bbox':[x,y,w,h], 'area':a, 'touch_edge': not (0 < x and 0 < y and x+w < depth.shape[1] and y+h < depth.shape[0]),
                              'world_centroid': xyz[rows,cols].mean(axis=0).tolist(),
                              'mean_hsv': hsv[rows,cols].mean(axis=0).tolist()})
            report[f'components_height_{lo:.3f}'] = comps
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps(report, ensure_ascii=False, indent=2))
    finally:
        env.close()

if __name__ == '__main__':
    main()
