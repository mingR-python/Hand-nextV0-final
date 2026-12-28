"""Simulation-only tilt feedback trial. Read poses, never set object states."""
import json, random, sys
from dataclasses import replace
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from full_tempo_ppo import RuntimeSorter, ROOT, OUT, net, network, ANGLES, states, CHECKPOINT, act, load_predictions
from scripts.sorting_pick_place import CLASSES


def upright(entity, cls):
    q=entity.get_quat().detach().cpu().numpy().reshape(4)
    axes=Rotation.from_quat(np.roll(q,-1)).as_matrix()
    if cls==1:
        return 0.,np.array([0.,0.,1.])
    axis=axes[:, np.argmax(abs(axes[2])) if cls==0 else 2]
    if axis[2]<0: axis=-axis
    return float(np.degrees(np.arccos(np.clip(axis[2],0,1)))),axis


class UprightSorter(RuntimeSorter):
    correct=False
    def placement(self,entity,class_id,slot=None):
        r=super().placement(entity,class_id,slot)
        angle,_=upright(entity,class_id)
        r.update(tilt_deg=angle,position_ok=r['placed'],upright_ok=angle<=10)
        if self.correct: r['placed']=bool(r['placed'] and r['upright_ok'])
        return r

    def execute(self,planned,class_id,slot,*,entity=None,color_id=None):
        def run(block):
            return super(UprightSorter,self).execute(block,class_id,slot,entity=entity,color_id=color_id)
        if entity is None or class_id==1 or planned[0][0].stage!='抬高避障':
            return run(planned)
        i=next(i for i,(c,_) in enumerate(planned) if c.stage=='下降至落点')
        samples=run(planned[:i]); rest=planned[i:]
        angle,axis=upright(entity,class_id)
        event=dict(entity=int(entity.idx),pre_drop=angle,corrected=False)
        self.events_pose.append(event)
        if self.correct and angle>2:
            # Rotate around the carried object's center, not the wrist. Try both equivalent end faces.
            center=entity.get_pos().flatten().clone()
            lever=self.wrist()-center
            goal=center.new_tensor(self.slot_centers[class_id][slot])
            goal[2]=self.env.table_z+CLASSES[class_id].height/2+.002
            base=self.quat.clone(); rot=Rotation.from_quat(np.roll(base.cpu().numpy(),-1))
            normal=np.cross(axis,[0.,0.,1.]); normal/=np.linalg.norm(normal)
            for degrees in ([angle,angle-180] if class_id==2 and angle>65 else [angle]):
                path=[]; q=self.arm.get_qpos().flatten(); n=max(16,int(abs(degrees)/1.5))
                def add(c,pos,t):
                    nonlocal q
                    delta=Rotation.from_rotvec(normal*np.radians(degrees*t))
                    quat=base.new_tensor(np.roll((delta*rot).as_quat(),1))
                    wrist=pos+lever.new_tensor(delta.apply(lever.cpu().numpy()))
                    q=act.solve(self.arm,self.link,quat,q,wrist)
                    if q is None: return False
                    path.append((quat,replace(c,wrist=wrist),q)); return True
                if not all(add(replace(rest[0][0],stage='空中扶正'),center,act.smooth(k/n)) for k in range(1,n+1)): continue
                for k,(c,_) in enumerate(rest):
                    if c.stage=='返回观察位': break
                    pos=goal
                    if c.stage=='下降至落点': pos=center.lerp(goal,act.smooth((k+1)/32))
                    elif c.stage=='抬手撤离':
                        pos=goal.lerp(center,act.smooth((k+1-sum(x.stage!='抬手撤离' for x,_ in rest[:k]))/28))
                    if not add(c,pos,1): break
                else: continue
                if c.stage!='返回观察位': continue
                if not all(add(replace(c,stage='恢复腕姿'),center,1-act.smooth(j/n)) for j in range(1,n+1)): continue
                back=self.plan([x for x,_ in rest[k:]],q)
                if back is None: continue
                event.update(corrected=True,rotation=degrees)
                try:
                    for self.quat,cmd,nominal in path:
                        samples.extend(run([(cmd,nominal)]))
                finally: self.quat=base
                samples.extend(run(back)); return samples
            event['fallback']='IK'
        return samples+run(rest)

    def attempt(self,detection,entity,*args,**kwargs):
        before=upright(entity,detection.class_id)[0]
        r=super().attempt(detection,entity,*args,**kwargs)
        if detection.class_id!=1:
            print('POSE',entity.idx,round(before,2),'->',round(upright(entity,detection.class_id)[0],2),self.events_pose[-1:] if 'final' in r else 'no delivery')
        return r


def main():
    torch.set_num_threads(1); seed=971005
    layout=json.loads((OUT/'layouts.json').read_text())[str(seed)]
    yaw=network(3).eval(); actor=net(4).eval()
    for model,path in [(yaw,ROOT/'model/actor.pt'),(actor,OUT/'runtime_6.pt')]:
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['actor'])
    def select(d,c): return ANGLES[int(yaw(states([dict(detection=d.position_m,class_id=c)])).argmax())]
    env=act.make_env(device='cpu',task='sorting_shape_color')
    try:
        pred=load_predictions(CHECKPOINT,env.device)
        for name in sys.argv[1:] or ['ppo','ppo_fix','baseline','baseline_fix']:
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            s=UprightSorter(env,pred,seed,layout_seed=layout,yaw_selector=select)
            s.mode=name.split('_')[0]; s.correct=name.endswith('_fix'); s.actor=actor; s.decisions=[]; s.events_pose=[]
            r=s.run(); final=r['final']
            count=sum(bool(v['position_ok'] and v['cycle_passed'] and v['upright_ok']) for v in final)
            print('RESULT',name,count,r['slot_order_ok'],s.steps,[(v['entity_id'],round(v['tilt_deg'],1),v['position_ok']) for v in final])
            act.write_json(OUT/f'upright_{name}.json',dict(seed=seed,layout=layout,strict_count=count,slots_ok=r['slot_order_ok'],steps=s.steps,events=s.events_pose,decisions=s.decisions,final=final))
    finally: env.close()

if __name__=='__main__': main()
