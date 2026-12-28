import json
from pathlib import Path
p=Path('outputs/paired_yaw_v1/tempo_screen/holdout60/paired_metrics.json');d=json.loads(p.read_text())['all_pairs']
rows=[('原速（偏航 PPO）','original'),('接近+搬运×0.9','fast')]
metrics=[('成功率','success','%',lambda x:f'{x*100:.1f}'),('平均控制步数','steps',' 步',lambda x:f'{x:.0f}'),('平均抓取尝试','attempts',' 次',lambda x:f'{x:.2f}'),('累计关节 L1 行程','joint_l1_rad',' rad',lambda x:f'{x:.1f}'),('手臂累计行程','arm_rad',' rad',lambda x:f'{x:.1f}'),('手指累计行程','hand_rad',' rad',lambda x:f'{x:.1f}')]
W,H=1100,1040; left=280; plot=650; color='#257de0'; y=120; sections=[]
for title,key,unit,fmt in metrics:
 a,b=d[key]['original'],d[key]['fast']; vals=[a,b]; lo=0 if key=='success' else min(vals)*.97; hi=100 if key=='success' else max(vals)*1.03
 sections.append(f'<g><text x="{left}" y="{y-25}" class="panel">{title}</text><line x1="{left}" y1="{y}" x2="{left+plot}" y2="{y}" class="axis"/>')
 for i,(label,which) in enumerate(rows):
  yy=y+25+i*34; x=left+(d[key][which]-lo)/(hi-lo)*plot
  sections.append(f'<text x="{left-15}" y="{yy+5}" text-anchor="end" class="label">{label}</text><line x1="{left}" y1="{yy}" x2="{x:.1f}" y2="{yy}" stroke="{color}" stroke-width="12" stroke-linecap="round"/><circle cx="{x:.1f}" cy="{yy}" r="8" fill="{color}"/><text x="{min(x+16,left+plot-5):.1f}" y="{yy+5}" class="value">{fmt(d[key][which])}{unit}</text>')
 sections.append(f'<text x="{left}" y="{y+100}" class="tick">{fmt(lo)}{unit}</text><text x="{left+plot}" y="{y+100}" text-anchor="end" class="tick">{fmt(hi)}{unit}</text></g>');y+=155
svg='''<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="1040" viewBox="0 0 1100 1040"><style>text{font-family:Arial,'Microsoft YaHei',sans-serif}.title{font-size:28px;font-weight:bold;fill:#191919}.sub{font-size:14px;fill:#666}.panel{font-size:18px;font-weight:bold;fill:#191919}.label,.value{font-size:14px;fill:#191919}.value{font-weight:bold}.tick{font-size:12px;fill:#666}.axis{stroke:#c9c9c9;stroke-width:1}</style><rect width="100%" height="100%" fill="#fff"/><text x="40" y="42" class="title">速度候选盲测：冻结偏航 PPO 后的完整九件分拣</text><text x="40" y="68" class="sub">n=60 个同布局配对场景；速度候选仅将“接近”和“搬运到分类区”阶段缩短 10%，其余阶段不变</text>'''+''.join(sections)+'''<text x="40" y="1010" class="sub">注：关节 L1 行程是动作量代理，不是电能；未读取力矩与功率，因此不宣称真实能耗下降。配对 CI 来自按场景 bootstrap。</text></svg>'''
out=Path('outputs/paired_yaw_v1/tempo_screen/holdout60/tempo_holdout_comparison.svg');out.write_text(svg,encoding='utf8');print(out)
