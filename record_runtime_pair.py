"""Record an honest matched replay of the frozen full-scene timing policies in WSL."""
from pathlib import Path
import json, subprocess, hashlib
import numpy as np
import torch
from PIL import Image, ImageDraw
from scripts.record_sorting_comparison import make_recording_env, DEFAULT_FONT, FPS
from scripts.sorting_pick_place import CHECKPOINT, SortingVideo, load_predictions
from paired_yaw_ppo import states
from yaw_ppo import ANGLES, network
from full_tempo_ppo import net, OPTIONS, RuntimeSorter
import random

ROOT=Path('outputs/paired_yaw_v1'); RUN=ROOT/'runtime_pilot_v2'; SEED=971005
OUT=RUN/'matched_971005_verified'

class LabeledVideo(SortingVideo):
    def __init__(self,*a,mode,blind,**kw):
        super().__init__(*a,**kw); self.mode=mode; self.blind=blind; self.tick=0; self.yaw_label=''
    def frame(self,*,repeat=1):
        if repeat==1:
            self.tick=self.sorter.steps
            if self.tick%4:return
        elif repeat not in (20,40):return
        pixels=self.camera.render(rgb=True,depth=False)[0]
        if isinstance(pixels,torch.Tensor): pixels=pixels.cpu().numpy()
        image=Image.fromarray(pixels).convert('RGB'); draw=ImageDraw.Draw(image)
        r=self.blind[self.mode]
        sorter=self.sorter
        if repeat==1 and sorter._progress_steps is not None and sorter.steps==sorter._progress_steps: return
        if repeat==1: sorter._progress_steps=sorter.steps
        label='原速' if self.mode=='baseline' else '逐件调速 PPO'
        tick=sorter.steps
        passed=len({d['entity'] for d in sorter.decisions if d['ok']})
        attempts=len(sorter.decisions)+int(sorter.current_attempt)
        counter=f'第 {attempts} 次尝试中' if sorter.current_attempt else f'已尝试 {attempts} 次'
        status=f'已通过 {passed}/9   |   {counter}'
        if repeat==40: status=self.title+'   |   定格'
        draw.rectangle((0,0,1920,92),fill='#101e32')
        draw.text((36,18),label+'   /   971005 优势案例',font=self.font,fill='white')
        draw.text((1880,18),status,font=self.font,fill='white',anchor='ra')
        draw.rectangle((0,985,1920,1080),fill='#101e32')
        stage = "结束" if repeat==40 else self.stage or "开局"
        draw.text((36,1001),f'重录 4×    仿真 {tick/20:.1f} 秒   |   {stage}',font=self.font,fill='#b9e5ff')
        draw.text((1880,1001),f'独立无录像测试：{r["elapsed_s"]:.2f} 秒  /  {r["attempts"]} 次尝试',font=self.font,fill='white',anchor='ra')
        n={20:20,40:40}.get(repeat,1)
        self.encoder.stdin.write(image.tobytes()*n); self.frames+=n

class RecordingRuntimeSorter(RuntimeSorter):
    """Only flag when an attempt is in progress; the evaluated controller logs outcomes."""
    current_attempt = False

    def attempt(self, *args, **kwargs):
        self.current_attempt = True
        try:
            return super().attempt(*args, **kwargs)
        finally:
            self.current_attempt = False

def main():
    torch.set_num_threads(1); torch.manual_seed(77)
    assert FPS==20
    OUT.mkdir()
    ref=json.loads((ROOT/'full/ppo/summary.json').read_text())
    yawpath=ROOT/'model/actor.pt'; speedpath=RUN/'runtime_6.pt'
    for path,key in ((CHECKPOINT,'checkpoint_sha256'),(yawpath,'yaw_sha256')):
        if hashlib.sha256(path.read_bytes()).hexdigest()!=ref[key]: raise ValueError(f'hash mismatch: {path}')
    time_rows=[json.loads(x) for x in (RUN/'time.jsonl').read_text().splitlines()]
    blind=next(r['runs'] for r in time_rows if r['seed']==SEED)
    layouts=json.loads((RUN/'layouts.json').read_text()); layout=layouts[str(SEED)]
    yp=torch.load(yawpath,weights_only=True,map_location='cpu'); ya=network(3).eval(); ya.load_state_dict(yp['actor'])
    sp=torch.load(speedpath,weights_only=True,map_location='cpu'); sa=net(4).eval(); sa.load_state_dict(sp['actor'])
    assert list(sp['options'].items())==list(OPTIONS.items()) and tuple(yp['angles'])==ANGLES
    env,cam=make_recording_env('cpu',task='sorting_shape_color'); pred=load_predictions(CHECKPOINT,env.device)
    report={'seed':SEED,'layout_seed':layout,'blind_test':blind,'replay':{},'note':'每侧为独立重录，非墙钟基准；视频回放为4×。显示的墙钟耗时来自无录像盲测。'}
    try:
        for mode in ('baseline','ppo'):
            dest=OUT/f'{mode}.mp4'
            with LabeledVideo(cam,dest,DEFAULT_FONT,mode=mode,blind=blind) as cap:
                random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
                def yaw(d,c): return ANGLES[int(ya(states([dict(detection=d.position_m,class_id=c)])).argmax())]
                sorter=RecordingRuntimeSorter(env,pred,SEED,cap,layout_seed=layout,yaw_selector=yaw)
                sorter.mode, sorter.actor, sorter.decisions = mode, sa, []
                sorter._progress_steps=None
                cap.sorter=sorter
                assert abs(env.sim_dt*env._n_phys_per_ctrl-.05)<1e-8
                cap.frame(repeat=20)
                result=sorter.run(); placed=sum(v['placed'] and v['cycle_passed'] for v in result['final'])
                report['replay'][mode]={'success':bool(result['success'] and result['slot_order_ok'] and placed==9),'placed':placed,'steps':result['steps'],'attempts':len(result['attempts']),'layout_seed':result['opening_marks']['layout_seed'],'slots':result['opening_marks']['true_slots'],'slot_order_ok':bool(result['slot_order_ok'])}
                o=result['opening_marks']; refrow=blind['baseline']
                assert o['layout_seed']==layout and o['true_slots']==refrow['slots']
                np.testing.assert_allclose(result['initial_positions_m'],refrow['initial'],atol=1e-5,rtol=0)
                np.testing.assert_allclose([t['position_m'] for t in o['targets']],refrow['targets'],atol=1e-5,rtol=0)
                row=report['replay'][mode]
                assert len(sorter.decisions)==row['attempts']
                row['matches_test']=all(row[k]==blind[mode][k] for k in ('placed','steps','success','attempts')) and all(
                    all(a[k]==b[k] for k in ('entity','ok','steps','option','yaw'))
                    for a,b in zip(sorter.decisions,blind[mode]['decisions'],strict=True))
                if not row['matches_test']: raise ValueError(f'{mode} replay differs from blind trial: {row} vs {blind[mode]}')
                cap.title=f"重录结束：{placed}/9 {'成功' if row['success'] else '未完成'}  |  {row['attempts']} 次尝试"
                cap.frame(repeat=40)
                row.update(frames=cap.frames,decisions=sorter.decisions)
                assert cap.frames==60+sorter.steps//4
                print(mode,placed,sorter.steps,cap.frames)
        a,b=report['replay']['baseline'],report['replay']['ppo']
        if a['layout_seed']!=b['layout_seed'] or a['slots']!=b['slots']: raise ValueError('layout mismatch')
    finally: env.close()
    (OUT/'replay.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    frames=[a['frames'],b['frames']]
    filt=''.join(f'[{i}:v]scale=1280:720,setsar=1,tpad=stop_mode=clone:stop={max(frames)-n}[v{i}];' for i,n in enumerate(frames))
    filt+='[v0][v1]hstack=inputs=2,drawbox=x=1278:y=0:w=4:h=ih:color=white:t=fill[v]'
    temp=OUT/'V0-vs-Speed-PPO.tmp.mp4'
    subprocess.run(['ffmpeg','-nostdin','-y','-v','error','-i',str(OUT/'baseline.mp4'),'-i',str(OUT/'ppo.mp4'),'-filter_complex',filt,'-map','[v]','-an','-c:v','libx264','-crf','18','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(temp)],check=True)
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(temp),'-f','null','-'],check=True)
    info=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','stream=width,height,r_frame_rate,nb_frames','-of','json',str(temp)]))['streams'][0]
    assert (info['width'],info['height'],info['r_frame_rate'],int(info['nb_frames']))==(2560,720,'20/1',max(frames))
    temp.rename(OUT/'Timing-PPO-971005.mp4'); print(info)
if __name__=='__main__': main()
