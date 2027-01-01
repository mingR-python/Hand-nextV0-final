
## 本分支补充内容（final-merged-final）

- `nextv1_evidence/`：NextV1 的脚本与 summary（push guard、hold gate、平面估计），**基于 Hand-nextV0 接口，不能直接在本工程运行**；
- `repeat221/`：seed-221 同布局两批 24 次汇总；
- `merge_compare/`、`scan_profile/`：合并包与 Hand-nextV0 的四布局对照，以及 seed-215 扫描计步；
- `合并差异说明.md`：两边源码行为差异与结论边界；
- 答辩 PPT/PDF、队友说明书、答辩手册、逐页讲稿。

## 尚未修复

seed 216 开局只识别 8/9 件，合并包默认与关扫描候选都在 0 步退出。原始 Hand-nextV0 在该布局也是 8/9，但能执行到最后。
