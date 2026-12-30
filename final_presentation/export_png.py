# -*- coding: utf-8 -*-
"""用 PowerPoint COM 把每页导出为 PNG，供人工检查排版。"""
from __future__ import annotations

import sys
from pathlib import Path

import win32com.client

def main():
    pptx = Path(sys.argv[1]).resolve()
    outdir = Path(sys.argv[2]).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    app = win32com.client.Dispatch("PowerPoint.Application")
    pres = app.Presentations.Open(str(pptx), WithWindow=False)
    try:
        for i, slide in enumerate(pres.Slides, 1):
            target = outdir / f"p{i:02d}.png"
            slide.Export(str(target), "PNG", 1600, 900)
            print("exported", target.name, flush=True)
    finally:
        pres.Close()
        app.Quit()

if __name__ == "__main__":
    main()
