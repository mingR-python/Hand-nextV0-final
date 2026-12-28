"""HandV2: evaluate high-level fixed yaw candidates with identical seeds."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import torch
from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv
YAW={"yaw0":0.0,"yaw_m35":-35.0,"yaw_p35":35.0,"yaw_m65":-65.0,"yaw_p65":65.0}
def run(yaw, n, base):
    e=ResidualGraspEnv(device="cpu", task="sorting_shape_color", yaw_deg=yaw)
    rows=[]
    try:
      for i in range(n):
        e._forced_seed=base+i; e.reset(); done=False; info={}; steps=0
        while not done:
          _,_,term,trunc,info=e.step(torch.zeros(22)); done=bool(term or trunc); steps+=1
        rows.append({"seed":base+i,"class_id":info.get("class_id"),"success":bool(info.get("success")),"push_m":float(info.get("max_push_m",0)),"steps":steps})
    finally:e.close()
    return rows
def main():
 p=argparse.ArgumentParser();p.add_argument('--episodes',type=int,default=60);p.add_argument('--base-seed',type=int,default=70000);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 out={}
 for name,yaw in YAW.items():
  rows=run(yaw,a.episodes,a.base_seed);out[name]={"yaw_deg":yaw,"n":len(rows),"success":sum(x['success'] for x in rows),"rate":sum(x['success'] for x in rows)/len(rows),"rows":rows};print(name,out[name]['success'],out[name]['n'],out[name]['rate'],flush=True)
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')
if __name__=='__main__':main()
