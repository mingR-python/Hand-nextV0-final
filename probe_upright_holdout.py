"""Simulation-only tilt feedback trial. Read poses, never set object states."""
import json, random, sys, os
PROFILE=os.environ.get("PROFILE", "near")
PROFILES={"near":(12,0.), "far":(12,1.)}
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
        if class_id==2 and upright(entity,2)[0]>60 and os.getenv('SCAN'):
            import copy
            state=self.env.scene.get_state(); obs=copy.deepcopy(self.obs); step=self.steps
            for residual in (0,12,24,32):
                for scale in (0.,.5,1.,1.6,2.,2.5):
                    self.env.scene.reset(state); self.obs=copy.deepcopy(obs); self.steps=step
                    self.residual=residual; self.open_scale=scale
                    self.drop(entity,class_id,slot,rest,run,[])
                    v=self.placement(entity,2,slot)
                    print('TEST',residual,scale,round(v['tilt_deg']),np.round(v['position_m'],3),v['placed'],self.events_pose[-1].get('degrees'))
            sys.exit(0)
        return self.drop(entity,class_id,slot,rest,run,samples)

    def drop(self,entity,class_id,slot,rest,run,samples):
        angle,axis=upright(entity,class_id)
        if not self.correct or class_id!=2 or angle<=10:
            return samples+run(rest)
        center=entity.get_pos().flatten().clone()
        lever=(self.wrist()-center).cpu().numpy()
        base=self.quat.clone()
        rot=Rotation.from_quat(np.roll(base.cpu().numpy(),-1))
        normal=np.cross(axis,[0.,0.,1.]); normal/=np.linalg.norm(normal)
        def turn(d): return Rotation.from_rotvec(normal*np.radians(d))
        event=dict(entity=int(entity.idx),pre_drop=angle,attempts=[])
        self.events_pose.append(event)
        goal=center.new_tensor(self.slot_centers[class_id][slot])
        closed,opened=rest[0][0].fingers,rest[-1][0].fingers
        # Leave enough room for the palm and wrist below the grasp point.
        options=[angle] if os.getenv('SCAN',PROFILE)=='near' else [angle-180]
        for full in options:
            deg=np.sign(full)*max(0.,abs(full)-self.residual)
            gap=max(.011,.058-turn(deg).apply(lever)[2])
            goal[2]=self.env.table_z+CLASSES[class_id].height/2+gap
            event['attempts'].append([float(deg),float(gap)])
            n=max(16,int(abs(deg)/1.5))
            path=[]; q=self.arm.get_qpos().flatten()
            def segment(stage,count,start,end,d0,d1,f0,f1):
                nonlocal q
                for j in range(1,count+1):
                    t=act.smooth(j/count); delta=turn(d0+(d1-d0)*t)
                    quat=base.new_tensor(np.roll((delta*rot).as_quat(),1))
                    wrist=start.lerp(end,t)+center.new_tensor(delta.apply(lever))
                    q=act.solve(self.arm,self.link,quat,q,wrist)
                    if q is None: return False
                    cmd=replace(rest[0][0],stage=stage,wrist=wrist,fingers=f0.lerp(f1,t))
                    path.append((quat,cmd,q))
                return True
            # Withdraw along the horizontal component of the wrist offset as fingers open.
            away=center.new_tensor(turn(deg).apply(lever)); away[2]=0
            retreat=goal+away*.42
            retreat[2]+=.01
            target=closed.lerp(opened,self.open_scale)
            from scripts.sorting_pick_place import joint_names
            for idx,name in enumerate(joint_names(self.env.robot.hand_ent)):
                if name.startswith(('ff','rf')): target[idx]=opened[idx]*.25
            if not (segment('空中扶正',n,center,center,0,deg,closed,closed)
                and segment('扶正后下降',40,center,goal,deg,deg,closed,closed)
                and segment('释放',4,goal,goal,deg,deg,closed,target)
                and segment('侧撤',18,goal,retreat,deg,deg,target,target)
                and segment('抬手撤离',32,retreat,center,deg,deg,target,opened)
                and segment('恢复腕姿',n,center,center,deg,0,opened,opened)): continue
            back=self.plan([c for c,_ in rest if c.stage=='返回观察位'],q)
            if not back: continue
            event['degrees']=float(deg); event['trace']={}
            try:
                for self.quat,cmd,nominal in path:
                    samples.extend(run([(cmd,nominal)]))
                    event['trace'][cmd.stage]=[round(upright(entity,2)[0],2),round(float(entity.get_pos()[2]),3),samples[-1]['contacts']]
            finally: self.quat=base
            return samples+run(back)
        event['fallback']='IK'
        return samples+run(rest)

    def attempt(self,detection,entity,place,slot,previous_failures,visible=frozenset()):
        before=upright(entity,detection.class_id)[0]
        if self.correct and detection.class_id==2 and before>10 and previous_failures>0:
            # Never re-use the pickup point once the cylinder has moved to the slot.
            detection=replace(detection,position_m=tuple(entity.get_pos().flatten().cpu().tolist()))
        r=super().attempt(detection,entity,place,slot,previous_failures,visible)
        self.decisions[-1]['initial_tilt']=before
        self.decisions[-1]['final_tilt']=upright(entity,detection.class_id)[0]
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
        for name in sys.argv[1:] or ['ppo_fix']:
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            s=UprightSorter(env,pred,seed,layout_seed=layout,yaw_selector=select)
            s.mode=name.split('_')[0]; s.correct=name.endswith('_fix'); s.actor=actor; s.decisions=[]; s.events_pose=[]
            s.residual,s.open_scale=PROFILES[PROFILE]
            r=s.run(); final=r['final']
            count=sum(bool(v['position_ok'] and v['cycle_passed'] and v['upright_ok']) for v in final)
            for v in final:
                v['error_mm']=float(np.linalg.norm(np.subtract(v['position_m'][:2],v['target_center_xy_m']))*1000)
            print('RESULT' ,name,count,r['slot_order_ok'],s.steps,[(v['entity_id'],round(v['tilt_deg'],1),v['position_ok']) for v in final])
            act.write_json(OUT/f'upright_split_{PROFILE}_{name}.json',dict(seed=seed,layout=layout,profile=PROFILE,success=bool(r["success"] and count==9),strict_count=count,slots_ok=r['slot_order_ok'],steps=s.steps,events=s.events_pose,decisions=s.decisions,final=final))
    finally: env.close()

if __name__=='__main__': main()
