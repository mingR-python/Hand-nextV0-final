# -*- coding: utf-8 -*-
"""报出每页内容的最底边，用于发现底部大片留白。"""
from __future__ import annotations
import sys
from pathlib import Path
import win32com.client

PT = 72.0
SLIDE_H = 7.5

app = win32com.client.Dispatch("PowerPoint.Application")
pres = app.Presentations.Open(str(Path(sys.argv[1]).resolve()), WithWindow=False)
try:
    print(f"{'页':>4} {'内容底边':>9} {'底部留白':>9}  最低的元素")
    for si, slide in enumerate(pres.Slides, 1):
        if si in (1, 16, 20):   # 全屏深色页不参与
            continue
        best = 0.0
        who = ""
        for shp in slide.Shapes:
            try:
                bottom = (shp.Top + shp.Height) / PT
                top = shp.Top / PT
            except Exception:
                continue
            # 跳过页脚区与整页背景
            if top > 6.95 or shp.Width / PT > 13.0:
                continue
            if bottom > best:
                best = bottom
                who = str(shp.Name)[:26]
        print(f"P{si:02d} {best:9.2f} {SLIDE_H-0.62-best:9.2f}  {who}")
finally:
    pres.Close(); app.Quit()
