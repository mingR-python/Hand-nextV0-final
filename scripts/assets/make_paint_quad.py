"""Write the 1 x 1 m UV-mapped slab used by ``dexsuite.utils.paint_canvas.PaintCanvas``.

A 1 x 1 x 0.001 m closed box whose +Z face (z = +0.0005) is the paintable canvas: UV (0,0) at its
(-x, -y) corner and (1,1) at (+x, +y), so ``u = x + 0.5`` and ``v = y + 0.5``. The other faces map to
UV (0,0). A closed volume is required because Genesis derives a mass from visual geometry when the
canvas is attached to a moving link.

Run from the repository root::

    python scripts/assets/make_paint_quad.py
"""  # 模块文档字符串：生成 PaintCanvas 使用的 1×1 米 UV 映射画板

from __future__ import annotations  # 启用延迟注解求值，允许前向引用

from pathlib import Path  # 导入 Path：路径拼接与文件操作

OUT = Path(__file__).resolve().parents[2] / "dexsuite" / "models" / "objects" / "task" / "paint_quad" / "paint_quad.obj"  # 输出路径：仓库根下的 paint_quad.obj

# 内嵌 OBJ 文本：一个 1×1×0.001 m 的封闭盒体，+Z 面为画布，UV = (x + 0.5, y + 0.5)
OBJ = """# paint_quad: 1 x 1 x 0.001 m slab, +Z face is the canvas with UV = (x + 0.5, y + 0.5)
v -0.5 -0.5 0.0005
v  0.5 -0.5 0.0005
v  0.5  0.5 0.0005
v -0.5  0.5 0.0005
v -0.5 -0.5 -0.0005
v  0.5 -0.5 -0.0005
v  0.5  0.5 -0.0005
v -0.5  0.5 -0.0005
vt 0.0 0.0
vt 1.0 0.0
vt 1.0 1.0
vt 0.0 1.0
vn 0.0 0.0 1.0
vn 0.0 0.0 -1.0
vn 0.0 -1.0 0.0
vn 1.0 0.0 0.0
vn 0.0 1.0 0.0
vn -1.0 0.0 0.0
f 1/1/1 2/2/1 3/3/1
f 1/1/1 3/3/1 4/4/1
f 5/1/2 7/1/2 6/1/2
f 5/1/2 8/1/2 7/1/2
f 1/1/3 6/1/3 2/1/3
f 1/1/3 5/1/3 6/1/3
f 2/1/4 7/1/4 3/1/4
f 2/1/4 6/1/4 7/1/4
f 3/1/5 8/1/5 4/1/5
f 3/1/5 7/1/5 8/1/5
f 4/1/6 5/1/6 1/1/6
f 4/1/6 8/1/6 5/1/6
"""  # 内嵌 OBJ 字符串结束（内容为顶点、UV、法线与三角面数据）


def main() -> None:  # 主函数：把内嵌 OBJ 文本写入目标文件
    OUT.parent.mkdir(parents=True, exist_ok=True)  # 递归创建输出目录（已存在则不报错）
    OUT.write_text(OBJ)  # 将 OBJ 文本写入输出文件
    print(f"wrote {OUT}")  # 打印写入路径


if __name__ == "__main__":  # 作为脚本直接运行时
    main()  # 执行主函数
