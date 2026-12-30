# 最终答辩交付包

本目录包含最终 PPT/PDF、队友说明书、逐页讲稿、PPT 源码、素材、实验驱动脚本和关键证据汇总。

## 内容

- `答辩_最终版.pptx` / `答辩_最终版.pdf`：15 页最终答辩材料
- `队友说明书_最终版.md`：运行、彩排、实验结论和常见问答
- `答辩手册.md` / `讲稿_逐页备注.md`：答辩准备资料
- `deck_simple.py`：PPT 生成源文件
- `assets/`：PPT 依赖的图片素材
- `experiments/`：push guard、hold gate、重复性检查等实验脚本
- `evidence/`：最终实验 summary、布局文件和执行报告

## 证据口径

正式流程仍使用已验证 baseline。push guard 被配对实验判定为增加成本；hold gate 仅证明无回归，未证明有效；桌面平面估计在正常桌面 3 个种子上回归通过，但倾斜桌面和外参漂移尚未验证。未知形状开放集、完整避障规划、主动 力控/触觉闭环不在最终交付中宣称完成。

## 复现 PPT

`deck_simple.py` 依赖 `python-pptx`、Pillow 和 PowerPoint 导出环境。源文件中的素材路径默认指向交流区原目录；本目录的 `assets/` 是随包保存的素材副本。
