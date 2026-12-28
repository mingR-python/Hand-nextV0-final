import json
from pathlib import Path
p=Path('outputs/paired_yaw_v1/tempo_screen/full_v2/summary.json'); d=json.loads(p.read_text())
rows=[]
for k,v in d.items(): rows.append(dict(name={'baseline':'原速','approach':'接近×0.9','carry':'搬运×0.9','both':'接近+搬运×0.9'}[k],key=k,success=v['success']/v['n']*100,steps=v['means']['steps'],arm=v['means']['arm_rad'],hand=v['means']['hand_rad']))
out=Path('outputs/paired_yaw_v1/tempo_screen/full_v2/tempo_comparison.svg')
W,H=850,900; left=170; top=100; plotw=600; rowh=110
# Separate panels, one metric per panel to avoid dual axes.
def panel(y,title,key,unit,color,fmt):
 vals=[r[key] for r in rows]; lo=0 if key=='success' else min(vals)*.985; hi=100 if key=='success' else max(vals)*1.015
 s=f'<g><text x="{left}" y="{y-25}" class="panel">{title}</text><line x1="{left}" y1="{y}" x2="{left+plotw}" y2="{y}" class="axis"/>'
 for i,r in enumerate(rows):
  yy=y+20+i*22; x=left+(r[key]-lo)/(hi-lo)*plotw
  s+=f'<line x1="{left}" y1="{yy}" x2="{x:.1f}" y2="{yy}" stroke="{color}" stroke-width="10" stroke-linecap="round"/><circle cx="{x:.1f}" cy="{yy}" r="7" fill="{color}"/><text x="{left-12}" y="{yy+5}" text-anchor="end" class="label">{r["name"]}</text><text x="{min(x+14,left+plotw-4):.1f}" y="{yy+5}" class="value">{fmt(r[key])}{unit}</text>'
 s+=f'<text x="{left}" y="{y+len(rows)*22+25}" class="tick">{fmt(lo)}{unit}</text><text x="{left+plotw}" y="{y+len(rows)*22+25}" text-anchor="end" class="tick">{fmt(hi)}{unit}</text></g>'
 return s
svg=f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><style>text{{font-family:Arial,'Microsoft YaHei',sans-serif}}.title{{font-size:28px;font-weight:bold;fill:#191919}}.sub{{font-size:14px;fill:#666}}.panel{{font-size:18px;font-weight:bold;fill:#191919}}.label,.value{{font-size:14px;fill:#191919}}.value{{font-weight:bold}}.tick{{font-size:12px;fill:#666}}.axis{{stroke:#c9c9c9;stroke-width:1}}</style><rect width="100%" height="100%" fill="#fff"/><text x="40" y="42" class="title">速度候选初筛：冻结 PPO 偏航后的完整九件分拣</text><text x="40" y="68" class="sub">n=12 同布局配对场景；固定候选比较，非速度 PPO 结果；误差条暂缺少逐场景方差，禁止把点估计解读为显著性</text>'''
svg+=panel(125,'完整场景成功率','success','%','#257de0',lambda x:f'{x:.0f}')
svg+=panel(330,'平均控制步数（越低越好）','steps',' 步','#257de0',lambda x:f'{x:.0f}')
svg+=panel(535,'平均手臂累计关节行程（越低越省动作）','arm',' rad','#257de0',lambda x:f'{x:.1f}')
svg+=panel(740,'平均手指累计关节行程（越低越省动作）','hand',' rad','#257de0',lambda x:f'{x:.1f}')
svg+='</svg>';out.write_text(svg,encoding='utf8');print(out)
