"""WSL: python record_yaw_pairs.py. Separate video runs, not holdout scores."""
from pathlib import Path
import subprocess as sp
import json, sys, hashlib
import numpy as np

root = Path('outputs/paired_yaw_v1/holdout120')
out = root/'video_compare'
actor = root.parent/'model/actor.pt'
seeds = [912017,912077,912000]

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def record(mode):
    from scripts import sorting_pick_place as app
    from PIL import Image, ImageDraw, ImageFont
    import torch
    # Sample once per four control steps, omitting presentation-only repetitions.
    class Capture(app.SortingVideo):
        def frame(self, *, repeat=1):
            if repeat==1:
                self.tick += 1
                if self.tick%4: return
            elif repeat not in (20,40): return
            elif repeat==20 and self.frames: return
            pixels=self.camera.render(rgb=True,depth=False)[0]
            if isinstance(pixels,torch.Tensor): pixels=pixels.cpu().numpy()
            image=Image.fromarray(pixels).convert('RGB')
            draw=ImageDraw.Draw(image)
            label='V0  /  BC-T  九角度轮换' if mode=='bc' else 'PPO  /  BC-T  自适应选角'
            draw.rectangle((0,0,1920,90),fill='#101e32')
            draw.text((36,16),label,font=self.font,fill='white')
            draw.text((1880,17),self.title,font=self.font,fill='white',anchor='ra')
            draw.rectangle((0,1000,1920,1080),fill='#101e32')
            draw.text((36,1010),f'{self.tick/20:.1f} s    '+(self.yaw_label if repeat==1 else ''),font=self.font,fill='#b9e5ff')
            draw.text((1880,1010),'仿真重录   /   4×' if repeat!=40 else '本轮结束  ·  定格',font=self.font,fill='white',anchor='ra')
            count={20:20,40:40}.get(repeat,1)
            self.encoder.stdin.write(image.tobytes()*count)
            self.frames+=count
    app.SortingVideo=Capture
    sys.argv=['sorting_pick_place','--task','sorting_shape_color','--device','cpu','--video','--seeds',*map(str,seeds),'--layout-seeds',str(out/'layouts.json'),'--yaw-policy',mode,'--output',str(out/mode)]
    if mode=='ppo': sys.argv.extend(['--yaw-checkpoint',str(actor)])
    app.main()

def main():
    out.mkdir()
    layouts=read(root/'layouts.json')
    (out/'layouts.json').write_text(json.dumps({s:layouts[str(s)] for s in seeds}))
    ref=read(root/'batch0/ppo/summary.json')
    for path,key in [(actor,'yaw_sha256'),(Path(ref['checkpoint']),'checkpoint_sha256')]:
        if hashlib.sha256(path.read_bytes()).hexdigest()!=ref[key]: raise ValueError(path)
    for m in ('bc','ppo'):
        sp.run([sys.executable,'-u',__file__,m],check=True)
    sp.run([sys.executable,'pair_audit.py',str(out),'--canonical',str(out/'layouts.json'),'--modes','bc','ppo'],check=True)
    audits=read(out/'paired_audit.json')['per_seed']
    for s in seeds:
        files=[]
        frames=[]
        report={}
        for m in ('bc','ppo'):
            path=Path(m)/f'seed-{s}.json'
            row=read(out/path)
            original=read(root/f'batch{(s-912000)//20}'/path)
            if not np.allclose(row['initial_positions_m'],original['initial_positions_m'],atol=1e-5,rtol=0) or row['opening_marks']['true_slots']!=original['opening_marks']['true_slots']: raise ValueError(path)
            v=row['video'];files.append(str(out/m/v['file'])); frames.append(v['frames'])
            assert v['fps']==20 and v['policy']==m
            report[m]=dict(holdout_success=original['success'],recording=audits[str(s)][m],attempts=[{k:a.get(k) for k in ('entity_id','wrist_yaw_deg','source_from_cache','success','failure_stage','reason')} for a in row['attempts']])
        (out/f'{s}-details.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
        filters=''.join(f'[{i}:v]scale=1280:720,setsar=1,tpad=stop_mode=clone:stop={max(frames)-n}[v{i}];' for i,n in enumerate(frames))
        filters+=f'[v0][v1]hstack=inputs=2,drawbox=x=1278:y=0:w=4:h=ih:color=white:t=fill,drawtext=fontfile=/mnt/c/Windows/Fonts/msyh.ttc:text=Seed\\ {s}:x=(w-tw)/2:y=12:fontsize=28:fontcolor=white:box=1:boxcolor=0x101e32:boxborderw=6[v]'
        tmp=out/f'{s}.tmp.mp4'
        sp.run(['ffmpeg','-nostdin','-v','error','-n','-i',files[0],'-i',files[1],'-filter_complex',filters,'-map','[v]','-an','-c:v','libx264','-crf','17','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],check=True)
        sp.run(['ffmpeg','-v','error','-xerror','-i',str(tmp),'-f','null','-'],check=True)
        got=int(sp.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=nb_frames','-of','csv=p=0',str(tmp)]))
        if got!=max(frames):raise ValueError((got,frames))
        tmp.rename(out/f'V0-vs-PPO-{s}.mp4')
        print('Verified',s,got,flush=True)

if __name__=='__main__':
    if len(sys.argv)==1: main()
    else: record(sys.argv[1])
