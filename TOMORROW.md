# 明天继续：Hand-nextV0 固定布局 PPO 配对

## 已完成
- 全量项目索引：[PROJECT_MASTER_INDEX.md](PROJECT_MASTER_INDEX.md)，扫描四个版本、提交包、交流区、PPO分析和本地 Claude 会话主题。
- 主线文档：[HAND_NEXT_V0.md](HAND_NEXT_V0.md)。
- HandV2 seed-211 分屏视频：[outputs/pair211/comparison.mp4](outputs/pair211/comparison.mp4)。BC-T/PPO 都是 9/9；不能当 PPO 提升证据。
- canonical layout map：[outputs/canonical_layouts.json](outputs/canonical_layouts.json)，来自 `outputs/round1/bc` 的已接受 `layout_seed`。

## 明天第一步
1. 检查 `scripts/sorting_pick_place.py` 顶部是否有 `import json`。
2. 把 `evaluate.sh` 转成 LF，避免 WSL 报 `$'\r'`。
3. 运行：`wsl.exe -d Ubuntu-22.04 -- bash evaluate.sh locked02`。
4. 三组应使用同一个 `outputs/canonical_layouts.json`：
   - `bc`：原版 BC-T；
   - `rule`：重观测/失败恢复；
   - `next`：恢复 + PPO 高层偏航。
5. 只有 `audit.py` 验证所有场景的 `layout_seed`、初始物体坐标、槽位和目标一致后，才读成功率、尝试次数、步数。

## 重要口径
- 完整场景 seed 是统计单位；单件 pilot 不是最终成绩。
- PPO 当前只有“可运行 + 改变偏航”的证据，没有稳定优于 BC-T 的证据。
- HandV0.1 最终 GPU 回归不是 6/6：至少 213、216 各有 8/9，214 当时仍需按最终 JSON 核对。
- 不要停止其他会话启动的 HandV0.1 任务；只停止自己启动的进程。
