# -*- coding: utf-8 -*-
"""用真实字体度量文字尺寸，给排版提供依据。

之前用「中文字宽 = 字号」估算，误差会累积成卡片溢出。这里改用 PIL 读取
微软雅黑字体做真实换行计算：行宽、行数、总高度都能算准。
"""

from __future__ import annotations

from functools import lru_cache

from PIL import ImageFont

REGULAR = r"C:/Windows/Fonts/msyh.ttc"
BOLD = r"C:/Windows/Fonts/msyhbd.ttc"

# 微软雅黑的单倍行距约为字号的 1.32 倍（ascent+descent）。
# PowerPoint 的 line_spacing 倍数乘在这个基础上再略收一点；
# 实测归纳为 1.15，偏保守（宁可高估，不要低估）。
LINE_FACTOR = 1.15


@lru_cache(maxsize=8)
def _font(size_pt: int, bold: bool) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(BOLD if bold else REGULAR, max(1, int(round(size_pt))))


def width(text: str, size: float, bold: bool = False) -> float:
    """一段文字在给定字号下的宽度（pt）。"""
    if not text:
        return 0.0
    # 按 4 倍字号取样以获得亚像素精度，再缩放回目标字号
    probe = 400
    f = ImageFont.truetype(BOLD if bold else REGULAR, probe)
    return f.getlength(text) * size / probe


def wrap_count(text: str, size: float, av: float, bold: bool = False) -> int:
    """把 text 按宽度 av（pt）换行，返回行数。

    PowerPoint 对中文按字断行、对英文按词断行；这里用字符级贪心近似，
    混合文本用「连续 ASCII 视为一个不可分单元」的规则。
    """
    if not text:
        return 1
    units: list[str] = []
    buf = ""
    for ch in text:
        if ord(ch) < 0x2E80 and ch not in "，。、；：（）「」·—":
            buf += ch
        else:
            if buf:
                units.append(buf)
                buf = ""
            units.append(ch)
    if buf:
        units.append(buf)

    lines, cur = 1, 0.0
    for u in units:
        w = width(u, size, bold)
        if cur + w <= av or cur == 0.0:
            cur += w
        else:
            lines += 1
            cur = w
    return lines


def para_height(text: str, size: float, av: float, *, bold: bool = False,
                line_spacing: float = 1.2, space_before: float = 0.0) -> float:
    """单个段落占用的高度（pt）。"""
    n = wrap_count(text, size, av, bold)
    return space_before + n * size * line_spacing * LINE_FACTOR


def block_height(paras, width_in: float) -> float:
    """一组段落占用的高度（英寸）。

    paras 与 deck_theme.text() 的入参同构：
      {"text"/"runs", "size", "bold", "line_spacing", "space_before"}
    """
    av = width_in * 72
    total = 0.0
    for spec in paras:
        size = spec.get("size", 14)
        bold = spec.get("bold", False)
        ls = spec.get("line_spacing", 1.18)
        sb = spec.get("space_before", 0) or 0
        runs = spec.get("runs")
        if runs:
            txt = "".join(t for t, _ in runs)
            size = max([kw.get("size", size) for _, kw in runs] + [size])
            bold = any(kw.get("bold", False) for _, kw in runs)
        else:
            txt = spec.get("text", "")
        total += para_height(txt, size, av, bold=bold, line_spacing=ls, space_before=sb)
    return total / 72.0


def fit_size(text: str, size: float, max_width_in: float, *, min_size: float = 20.0,
             bold: bool = True, step: float = 0.5) -> float:
    """把字号缩到能在一行内放下（不低于 min_size）。"""
    av = max_width_in * 72
    while size > min_size and width(text, size, bold) > av:
        size -= step
    return size


def one_line_height(size: float, line_spacing: float = 1.2) -> float:
    """单行文字占用的高度（英寸）。"""
    return size * line_spacing * LINE_FACTOR / 72.0
