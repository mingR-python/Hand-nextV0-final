from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
from scripts.sorting_pick_place import Sorter
from scripts import train_sorting_act as act
from scripts.sorting_demo import CAMERA_NAME
from dexsuite.environments.single.sorting.perception import perceive_shape_shade


def census(sorter, entity_id):
    sorter.obs['cameras'] = sorter.env.camera_sys.render_all()
    frames = sorter.obs['cameras'][CAMERA_NAME]
    rgb, depth = frames['rgb'].cpu().numpy(), frames['depth'].cpu().numpy()
    cam = sorter.camera
    objects, _ = perceive_shape_shade(rgb, depth, cam.intrinsics, cam.extrinsics,
                                      near=cam.near, far=cam.far, table_z=sorter.env.table_z)
    by_hue = {}
    for hue in (0, 10, 20, 40, 60, 90, 120, 150, 170):
        found, _ = perceive_shape_shade(rgb, depth, cam.intrinsics, cam.extrinsics,
                                        near=cam.near, far=cam.far, table_z=sorter.env.table_z,
                                        hue_hint=hue)
        by_hue[str(hue)] = [{'class': int(d.class_id), 'position_m': d.position_m,
                             'bbox': list(d.bbox_px), 'value': float(d.value)} for d in found]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    H,W = depth.shape
    pix = np.stack(np.mgrid[0:H,0:W][::-1],axis=-1).astype(float)+.5
    cp = (np.concatenate([pix,np.ones((H,W,1))],axis=-1) @ np.linalg.inv(cam.intrinsics).T)*depth[...,None]
    wf = np.linalg.inv(cam.extrinsics)
    xyz = cp @ wf[:3,:3].T + wf[:3,3]
    mask = (np.isfinite(depth) & (xyz[...,2] > sorter.env.table_z+.008) & (xyz[...,2] < sorter.env.table_z+.12) & (hsv[...,1] > 80) & (hsv[...,2] > 50)).astype(np.uint8)
    n,labels,stats,_ = cv2.connectedComponentsWithStats(mask,8)
    comps=[]
    for lab in range(1,n):
        x,y,w,h,a=map(int,stats[lab])
        if a<10: continue
        rows,cols=np.nonzero(labels==lab)
        comps.append({'bbox':[x,y,w,h],'area':a,'touch_edge':not(0<x and 0<y and x+w<W and y+h<H),'centroid_world_m':xyz[rows,cols].mean(axis=0).tolist()})
    match = sorter.associated_objects(objects).get(entity_id)
    e=sorter.entities[entity_id]
    return {'entity_pos_m':e.get_pos().cpu().tolist(),'velocity_m_s':e.get_vel().cpu().tolist(),
            'associated_target_position_m':None if match is None else match.position_m,
            'detections':[{'class':int(d.class_id),'position_m':d.position_m,'bbox':list(d.bbox_px),'value':float(d.value)} for d in objects],
            'hue_probe_detections': by_hue,
            'raw_components':comps}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--task-seed',type=int,default=216)
    ap.add_argument('--layout-seed',type=int,default=4208855053)
    ap.add_argument('--entity',type=int,default=13)
    ap.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    if args.output.exists(): ap.error(f'output exists: {args.output}')
    env=act.make_env(device=args.device,task='sorting_shape_color')
    try:
        sorter=Sorter(env,None,args.task_seed,layout_seed=args.layout_seed,recovery=True)
        target=sorter.entities[args.entity]
        start=target.get_pos().cpu().tolist()
        moved=[.3191,.3898,float(start[2])]
        target.set_pos(target.get_pos().new_tensor(moved))
        after=census(sorter,args.entity)
        reveal_ok=sorter.reveal()
        post=census(sorter,args.entity)
        report={'status':'synthetic position jump plus real reveal; not actual collision replay',
                'task_seed':args.task_seed,'layout_seed':args.layout_seed,'entity_id':args.entity,
                'start_position_m':start,'synthetic_position_m':moved,'after_move':after,
                'reveal_ok':bool(reveal_ok),'after_reveal':post}
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
        print(json.dumps({'reveal_ok':reveal_ok,'after_move':after,'after_reveal':post},ensure_ascii=False,indent=2))
    finally:
        env.close()
if __name__=='__main__': main()
