# -*- coding: utf-8 -*-
"""极简排版工具：白底黑字，一处强调色，图上直接标注。

不用卡片、色条、KPI 块、英文小标——那些是模板感的主要来源。
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

import measure

FONT = "Microsoft YaHei"

BLACK = RGBColor(0x1A, 0x1A, 0x1A)
INK = RGBColor(0x22, 0x22, 0x22)
GRAY = RGBColor(0x55, 0x55, 0x55)
LIGHT = RGBColor(0x8A, 0x8A, 0x8A)
RULE = RGBColor(0xC8, 0xC8, 0xC8)
RED = RGBColor(0xC0, 0x39, 0x2B)      # 强调 / 标注
BLUE = RGBColor(0x1F, 0x5C, 0x99)     # 次强调
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
PALE = RGBColor(0xF4, 0xF4, 0xF2)

W, H = 13.333, 7.5
M = 0.85                     # 页边距
CW = W - 2 * M


def font(run, size, bold=False, color=INK, italic=False):
    f = run.font
    f.size = Pt(size)
    f.bold = bold
    f.italic = italic
    f.color.rgb = color
    f.name = FONT
    rPr = run._r.get_or_add_rPr()
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        ea = rPr.makeelement(qn("a:ea"), {})
        rPr.append(ea)
    ea.set("typeface", FONT)


def page(prs, white=True):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    if white:
        shp = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(W), Inches(H))
        shp.fill.solid()
        shp.fill.fore_color.rgb = WHITE
        shp.line.fill.background()
        shp.shadow.inherit = False
    return s


def txt(s, x, y, w, paras, h=None, anchor=MSO_ANCHOR.TOP):
    """paras: [{"text"/"runs", "size", "bold", "color", "space_before", "line_spacing", "align"}]"""
    if h is None:
        h = measure.block_height(_norm(paras), w) + 0.1
    box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, spec in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = spec.get("align", PP_ALIGN.LEFT)
        p.line_spacing = spec.get("line_spacing", 1.32)
        if spec.get("space_before"):
            p.space_before = Pt(spec["space_before"])
        size = spec.get("size", 15)
        bold = spec.get("bold", False)
        color = spec.get("color", INK)
        runs = spec.get("runs") or [(spec.get("text", ""), {})]
        for t, kw in runs:
            r = p.add_run()
            r.text = t
            font(r, kw.get("size", size), kw.get("bold", bold), kw.get("color", color),
                 kw.get("italic", spec.get("italic", False)))
    return box


def _norm(paras):
    out = []
    for sp in paras:
        d = dict(sp)
        d.setdefault("size", 15)
        out.append(d)
    return out


def heading(s, text, sub=None, *, y=0.62, size=27):
    """大白话标题：黑字，左对齐，下面一条细线。"""
    size = measure.fit_size(text, size, CW, bold=True, min_size=19)
    txt(s, M, y, CW, [{"text": text, "size": size, "bold": True, "color": BLACK}])
    ty = y + size / 72 * 1.4 + 0.06
    if sub:
        txt(s, M, ty, CW, [{"text": sub, "size": 14, "color": GRAY, "line_spacing": 1.3}])
        ty += measure.block_height([{"size": 14, "text": sub, "line_spacing": 1.3}], CW) + 0.05
    ln = s.shapes.add_connector(1, Inches(M), Inches(ty + 0.12), Inches(W - M), Inches(ty + 0.12))
    ln.line.color.rgb = RULE
    ln.line.width = Pt(0.9)
    return ty + 0.34


def pic(s, path, x, y, w, h=None, *, crop_fill=True):
    """放图。h 为空则按原比例。"""
    path = Path(path)
    with Image.open(path) as im:
        pw, ph = im.size
    if h is None:
        h = w * ph / pw
    p = s.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))
    if crop_fill:
        target, src = w / h, pw / ph
        if src > target:
            f = (1 - target / src) / 2
            p.crop_left = p.crop_right = f
        elif src < target:
            f = (1 - src / target) / 2
            p.crop_top = p.crop_bottom = f
    return p


def callout(s, img_x, img_y, img_w, img_h, *, at=(0.5, 0.5), to=(0.2, 0.2),
            label="", color=RED, size=13, side="right"):
    """在图上画一个标注：从图内一点拉一条线到旁边写文字。

    at  相对图片的落点 (0~1)
    to  相对图片的文字位置 (0~1)，可超出 0~1 写到图外
    """
    ax, ay = img_x + img_w * at[0], img_y + img_h * at[1]
    tx, ty = img_x + img_w * to[0], img_y + img_h * to[1]

    # 落点小圆
    d = 0.11
    dot = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(ax - d / 2), Inches(ay - d / 2),
                             Inches(d), Inches(d))
    dot.fill.solid()
    dot.fill.fore_color.rgb = color
    dot.line.color.rgb = WHITE
    dot.line.width = Pt(1.2)
    dot.shadow.inherit = False

    # 引线
    ln = s.shapes.add_connector(1, Inches(ax), Inches(ay), Inches(tx), Inches(ty))
    ln.line.color.rgb = color
    ln.line.width = Pt(1.4)

    if label:
        lw = measure.width(label, size, bold=True) / 72 + 0.16
        lh = size * 1.32 * measure.LINE_FACTOR / 72 + 0.1
        if side == "right":
            bx = tx + 0.05
        else:
            bx = tx - lw - 0.05
        by = ty - lh / 2
        txt(s, bx, by, lw, [{"text": label, "size": size, "bold": True, "color": color}],
            h=lh, anchor=MSO_ANCHOR.MIDDLE)


def tag(s, x, y, text, *, color=RED, size=12):
    """图上的小标签（实心底色 + 白字），用来标「这里抓空了」这种。"""
    w = measure.width(text, size, bold=True) / 72 + 0.22
    h = size * 1.32 * measure.LINE_FACTOR / 72 + 0.12
    shp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y),
                            Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = color
    shp.line.fill.background()
    shp.shadow.inherit = False
    try:
        shp.adjustments[0] = 0.18
    except Exception:
        pass
    tf = shp.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.word_wrap = False
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    font(r, size, True, WHITE)
    return shp


def simple_table(s, x, y, w, rows, widths, *, size=13, head_size=12.5, row_h=0.42,
                 align=None, mark_rows=(), mark_color=RED):
    """极简表格：只有表头下一条线，无斑马纹、无边框。"""
    nrow, ncol = len(rows), len(rows[0])
    tot = sum(widths)
    ws = [w * c / tot for c in widths]

    heights = []
    for i, row in enumerate(rows):
        fs = head_size if i == 0 else size
        # 单元格左右边距合计 0.10 英寸（见下方 margin_left/right），按 0.12 留余量
        lines = max(measure.wrap_count(str(c), fs, (ws[j] - 0.12) * 72, bold=(i == 0))
                    for j, c in enumerate(row))
        heights.append(max(row_h, lines * fs * 1.3 * measure.LINE_FACTOR / 72 + 0.16))

    total_h = sum(heights)
    gt = s.shapes.add_table(nrow, ncol, Inches(x), Inches(y), Inches(w), Inches(total_h))
    tbl = gt.table
    tbl._tbl.tblPr.set("bandRow", "0")
    tbl._tbl.tblPr.set("firstRow", "0")
    for j, wi in enumerate(ws):
        tbl.columns[j].width = Inches(wi)

    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(heights[i])
        for j, cell_text in enumerate(row):
            c = tbl.cell(i, j)
            c.margin_left = Inches(0.06)
            c.margin_right = Inches(0.04)
            c.margin_top = c.margin_bottom = Inches(0.04)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            c.fill.fore_color.rgb = WHITE
            tf = c.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            if align:
                p.alignment = align[j]
            r = p.add_run()
            r.text = str(cell_text)
            if i == 0:
                font(r, head_size, True, GRAY)
            else:
                col = mark_color if i in mark_rows else (INK if j == 0 else GRAY)
                font(r, size, i in mark_rows or j == 0, col)

    # 表头下的一条线
    yline = y + heights[0]
    ln = s.shapes.add_connector(1, Inches(x), Inches(yline), Inches(x + w), Inches(yline))
    ln.line.color.rgb = INK
    ln.line.width = Pt(1.1)
    return y + total_h


def pagenum(s, n):
    txt(s, W - M - 1.0, H - 0.42, 1.0,
        [{"text": str(n), "size": 10, "color": LIGHT, "align": PP_ALIGN.RIGHT}], h=0.22)


def notes(s, t):
    s.notes_slide.notes_text_frame.text = t


class Flow:
    """纵向内容流：每次 add 后自动推进 y，避免手算坐标导致溢出。

    用法：
        f = Flow(s, M, y, 5.4)
        f.p(...)          # 段落
        f.gap(0.2)        # 空隙
        y_end = f.y
    """

    def __init__(self, s, x, y, w):
        self.s, self.x, self.y, self.w = s, x, y, w

    def p(self, paras, gap_after=0.0):
        h = measure.block_height([dict(p, **{"size": p.get("size", 15)}) for p in paras], self.w)
        txt(self.s, self.x, self.y, self.w, paras, h=h)
        self.y += h + gap_after
        return self

    def gap(self, d):
        self.y += d
        return self

    def bottom(self):
        return self.y
