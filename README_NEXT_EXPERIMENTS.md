# Hand-nextV0 本轮实验的复现入口

所有命令在 WSL Ubuntu-22.04 + `~/dexsuite-env` 下运行，工作目录为仓库根。
每个入口都会创建**全新输出目录**，不会覆盖旧结果。

## 主要脚本

| 脚本 | 作用 | 关键参数 |
|---|---|---|
| `pair_v3.sh <out_name>` | canonical 布局 6 seed 配对（bc vs rule） | 固定用 `outputs/canonical_layouts.json` |
| `pair_heldout.sh <out_name> "<seeds>"` | 留出 seed 配对（不指定布局表） | 如 `'217 218 219 220 221 222'` |
| `pair_audit.py <out_dir>` | 配对审计：layout_seed / 初始坐标 / 目标 / true_slots | 只报告审计通过结果；不符时 exit 2 |
| `det_repeat.sh <out_name> "<seeds>" <n>` | 同配置重复 n 次，测场景级可复现性 | 需先在布局表里补上该 seed |
| `probe_tcp_offset.py` | 核实 `tcp_pos − eef_pos` 是否固定偏移 | 只读 |
| `det_slots.py` | 核实 `object_slots` 跨进程可复现 | 只读 |

## 探针与分析（`scripts/reinforcement_learning/skrl/`）

| 脚本 | 作用 |
|---|---|
| `probe_candidates_v2.py --layouts N --base-seed S --output DIR` | 严格偏航候选枚举：5 条 trial（3×0° + ±35°）、完整指纹校验 |
| `probe_candidates_resume.py --layouts N --base-seed S --resume OLD --output NEW` | 断点续跑，物理 NaN 不会毁掉整批 |
| `analyze_contact_phases.py --layouts N --yaws 0 -35 35 --output DIR` | 分阶段碰撞/推动分析（用 eef 对命令腕位） |

## 本轮最终结果

- 配对：`outputs/pair11_final`（canonical）、`outputs/held05_final`（留出 217–222）
- 候选枚举：`outputs/today02/probe_a`、`probe_b_resume`、`probe_c`（共 300 layout）
- 碰撞分析：`outputs/today02/contact_b`
- 小规模 PPO：`outputs/today02/ppo_small`
- 完整结论：`outputs/handnext_execution_report.md`

## 注意

- `scripts/sorting_pick_place.py` 的恢复语义（真实到位判定、盲重试预算、丢失判定）
  **只在 `--recovery` 模式下生效**；不加该参数时保持原版 BC-T 行为，作为对照组。
- `dexsuite/.../layout.py` 的 `SHADE_ASSIGNMENT_SEED` 修复了「同一 layout_seed 明度分配不同」的缺陷。
  修复前的历史批次（`outputs/round1`、`locked02` 等）的槽位配对结论**不可引用**。
