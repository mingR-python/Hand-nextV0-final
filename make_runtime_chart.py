import json, statistics
from pathlib import Path
rows=[json.loads(x) for x in Path('outputs/paired_yaw_v1/runtime_pilot_v2/time.jsonl').read_text().splitlines()]
order=[('原速 BC-T','baseline'),('接近加速','approach'),('搬运加速','carry'),('接近+搬运加速','both'),('速度 PPO','ppo')]
metrics=[('完整九件成功率','success','%',lambda x:f'{x/len(rows)*100:.1f}'),('平均电脑实际耗时','elapsed_s',' 秒',lambda x:f'{x:.2f}'),('平均仿真动作时长','sim_s',' 秒',lambda x:f'{x:.1f}'),('平均控制步数','steps',' 步',lambda x:f'{x:.0f}'),('平均抓取尝试','attempts',' 次',lambda x:f'{x:.2f}')]
W,H=1180,900;left=290;plot=700;y=120;blue='#257de0'
values={}
for title,key,unit,fmt in metrics:
 vals=[]
 for _,k in order:
  raw=[r['runs'][k]['success'] for r in rows] if key=='success' else [r['runs'][k][key] for r in rows]
  vals.append(sum(raw) if key=='success' else statistics.mean(raw))
 values[key]=vals
svg='''<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="1130" viewBox="0 0 1180 1130"><style>text{font-family:Arial,'Microsoft YaHei',sans-serif}.title{font-size:28px;font-weight:bold;fill:#191919}.sub{font-size:14px;fill:#666}.panel{font-size:18px;font-weight:bold;fill:#191919}.label,.value{font-size:14px;fill:#191919}.value{font-weight:bold}.tick{font-size:12px;fill:#666}.axis{stroke:#c9c9c9;stroke-width:1}</style><rect width="100%" height="100%" fill="#fff"/><text x="40" y="42" class="title">完整九件分拣：原速、固定加速与速度 PPO</text><text x="40" y="68" class="sub">n=12 个同布局配对场景；BC-T 与偏航 PPO 冻结；电脑耗时不含仿真器启动和模型加载</text>'''
for title,key,unit,fmt in metrics:
 vals=values[key]
 lo=0;hi=len(rows) if key=='success' else max(vals)*1.03
 svg+=f'<g><text x="{left}" y="{y-22}" class="panel">{title}</text><line x1="{left}" y1="{y}" x2="{left+plot}" y2="{y}" class="axis"/>'
 for i,((label,k),v) in enumerate(zip(order,vals)):
  yy=y+24+i*28;x=left+(v-lo)/(hi-lo)*plot
  svg+=f'<text x="{left-14}" y="{yy+5}" text-anchor="end" class="label">{label}</text><line x1="{left}" y1="{yy}" x2="{x:.1f}" y2="{yy}" stroke="{blue}" stroke-width="11" stroke-linecap="round"/><circle cx="{x:.1f}" cy="{yy}" r="7" fill="{blue}"/><text x="{x+16:.1f}" y="{yy+5}" class="value">{fmt(v)}{unit}</text>'
 svg+=f'<text x="{left}" y="{y+158}" class="tick">{fmt(lo)}{unit}</text><text x="{left+plot}" y="{y+158}" text-anchor="end" class="tick">{fmt(hi)}{unit}</text></g>';y+=198
svg+='''<text x="40" y="1104" class="sub">全部 12 场含原速失败的 1 场，PPO 平均少用 2.34 秒；双方均成功的 11 场仅少用 0.13 秒。固定接近＋搬运平均最快（28.41 秒）。</text></svg>'''
out=Path('outputs/paired_yaw_v1/runtime_pilot_v2/runtime_comparison.svg');out.write_text(svg,encoding='utf8');print(out)
