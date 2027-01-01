"""Correct Genesis 0.4.3 dynamics ownership for floating right Sharpa hands.

Genesis attach() joins the link tree but leaves separate entity ranges. Its
per-entity CRB reduction consequently omits the hand payload from upstream
wrist links, and its block mass matrix omits wrist/finger coupling. Coalescing
only the solver's ranges restores one physical tree while keeping the two
public robot handles and their local indices.
"""
# 中文释义：修正 Genesis 0.4.3 中“漂浮右手 Sharpa 手”的动力学归属。attach() 只连接连杆树却保留独立实体区间，
# 导致上游腕部连杆缺少手部负载、块质量矩阵缺少腕指耦合；仅合并求解器区间即可恢复单一物理树，同时保留两个公开机器人句柄及其本地索引。
from __future__ import annotations  # 启用延迟注解求值

import math  # 数学函数库
from types import MethodType  # 用于把函数绑定为实例方法

import numpy as np  # 数值计算库


def _attachment_plan(solver):
    """Plan supported contiguous groups without modifying model/API objects."""
    # 中文释义：在不修改模型/API 对象的前提下，规划受支持的连续实体分组。
    entities = solver.entities  # 求解器实体列表
    owners = {id(entity): i for i, entity in enumerate(entities)}  # 实体 id 到索引的映射
    tree_owners = list(range(len(entities)))  # 每个实体的物理树归属，初始为自身
    for child, entity in enumerate(entities):  # 遍历实体及索引
        base = entity.links[0]  # 取实体基连杆
        if base.parent_idx < 0:  # 无父连杆（根）
            continue  # 跳过
        parent = owners[id(solver.links[base.parent_idx].entity)]  # 找父连杆所属实体索引
        if parent != child:  # 若父实体不是自身
            if parent >= child:  # 父实体索引不小于子实体（违反先父后子顺序）
                raise RuntimeError("Attached dynamics requires parent-first entities")  # 报错要求父实体在前
            tree_owners[child] = tree_owners[parent]  # 继承父实体的树归属
    groups = []  # 分组列表
    for root in sorted(set(tree_owners)):  # 按树根遍历
        group = [i for i, owner in enumerate(tree_owners) if owner == root]  # 收集同一树根的实体索引
        names = [entities[i].links[0].name for i in group]  # 取各实体基连杆名
        # Keep unrelated robot/model arrangements on their existing path.  # 保持无关机器人/模型在原有路径上
        if not names or names[0] != "gantry_x" or "right_hand_C_MC" not in names:  # 仅处理 gantry_x 加右手组合
            continue  # 跳过其他组合
        if names != ["gantry_x", "right_hand_C_MC"]:  # 组合不是恰好这两者
            raise RuntimeError("Floating Sharpa dynamics supports one attached hand per wrist")  # 报错：每个腕只支持一只手
        if group != list(range(group[0], group[-1] + 1)):  # 分组索引不连续
            raise RuntimeError("Floating Sharpa entities must have contiguous solver ranges")  # 报错：求解器区间必须连续
        for prop in ("gravity_compensation", "is_local_collision_mask"):  # 检查组内属性一致性
            if any(getattr(entities[i], prop) != getattr(entities[root], prop) for i in group):  # 若组内某属性不一致
                raise RuntimeError(f"Floating Sharpa attachment has mixed {prop}")  # 报错
        groups.append(group)  # 记录合法分组
    if not groups:  # 无需要处理的分组
        return None  # 返回 None 表示无需修补

    physics_owners = np.arange(len(entities), dtype=np.int32)  # 每个实体的物理归属数组，初始为自身
    spans = {}  # 存储 dof/link/geom 的起止区间
    for name in ("dof", "link", "geom"):  # 遍历三类区间
        starts = np.array([getattr(e, name + "_start") for e in entities], dtype=np.int32)  # 各类起始索引
        ends = np.array([getattr(e, name + "_end") for e in entities], dtype=np.int32)  # 各类结束索引
        for group in groups:  # 遍历每个分组
            if any(ends[a] != starts[b] for a, b in zip(group, group[1:])):  # 相邻实体区间不连续
                raise RuntimeError(f"Floating Sharpa attachment has noncontiguous {name} spans")  # 报错
            end = int(ends[group[-1]])  # 取组末结束索引
            ends[group[0]] = end  # 组首结束索引扩展到组末
            for child in group[1:]:  # 组内其余实体
                starts[child] = ends[child] = end  # 子实体区间归零（并入父实体）
                physics_owners[child] = group[0]  # 子实体物理归属指向组首
        spans[name] = (starts, ends)  # 记录该类区间
    public = [{key: getattr(e, key) for key in (  # 保存每个实体公开区间属性的快照
        "idx", "dof_start", "dof_end", "q_start", "q_end",
        "link_start", "link_end", "geom_start", "geom_end",
    )} for e in entities]
    return {"owners": physics_owners, "groups": groups, "spans": spans, "public_ranges": public}  # 返回修补计划


def _collision_filter_inputs(solver):
    # These are the Python model inputs used by native collider pair filtering.
    # Runtime physics ownership must not alter geometry/entity identities.
    # 中文释义：这些是原生碰撞对过滤所用的 Python 模型输入；运行时物理归属不得改变几何/实体身份。
    return tuple((  # 为每个几何体生成身份元组
        id(g), id(g.entity), g.link.idx, g.link.root_idx, g.link.is_fixed,  # 几何体/实体/连杆身份信息
        g.contype, g.conaffinity, g.entity.is_local_collision_mask,  # 碰撞类型与亲和性
        g.friction, g.type,  # 摩擦与几何类型
    ) for g in solver.geoms)  # 遍历所有几何体


def prepare_attached_dynamics(scene) -> bool:
    """Install build hooks on this solver only, immediately before scene.build.

    The compatibility repair is restricted to Genesis 0.4.3 and contiguous
    floating/right-Sharpa pairs. Other robot arrangements and engine versions
    are left unchanged. Unsupported modes on the affected pair fail explicitly.
    """
    # 中文释义：仅在 scene.build 前为当前求解器安装构建钩子。兼容性修复限定 Genesis 0.4.3 且为连续“漂浮/右手 Sharpa”组合；其他机器人布局与引擎版本保持不变。
    import genesis as gs  # 导入 Genesis 主模块
    from genesis.utils.misc import qd_to_numpy  # 导入四维向量转 numpy 的工具

    solver = scene.sim.rigid_solver  # 取场景刚体求解器
    if gs.__version__ != "0.4.3" or getattr(solver, "_dexsuite_attached_dynamics_prepared", False):  # 非目标版本或已准备
        return False  # 返回 False
    # An explicitly installed diagnostic prototype already supplies this repair.  # 已显式安装诊断原型则无需重复
    if getattr(type(solver), "_attachment_prototype_installed", False):  # 原型已安装
        return False  # 返回 False
    plan = _attachment_plan(solver)  # 生成修补计划
    if plan is None:  # 无计划
        return False  # 返回 False
    original_config = solver._build_static_config  # 保存原始静态配置构建方法
    original_fields = solver._init_entity_fields  # 保存原始实体字段初始化方法

    def configure(self):  # 包装后的静态配置构建
        original_config()  # 先执行原始构建
        config = self._static_rigid_sim_config  # 取刚体仿真配置
        if config.requires_grad or config.use_hibernation or config.enable_heterogeneous:  # 不支持的模式
            raise RuntimeError("Floating Sharpa dynamics repair does not support gradients, hibernation or heterogeneous models")  # 报错
        max_dofs = int(max(plan["spans"]["dof"][1] - plan["spans"]["dof"][0]))  # 计算单实体最大自由度
        config.max_n_dofs_per_entity = max_dofs  # 写入最大自由度
        config.max_n_links_per_entity = int(max(plan["spans"]["link"][1] - plan["spans"]["link"][0]))  # 写入最大连杆数
        config.max_n_geoms_per_entity = int(max(plan["spans"]["geom"][1] - plan["spans"]["geom"][0]))  # 写入最大几何数
        if gs.backend != gs.cpu:  # 非 CPU 后端
            import quadrants as qd  # 导入 quadrants 模块
            shared_kb = 32.0 if gs.backend == gs.metal else 48.0  # 按后端选择共享内存大小（KB）
            max_warps = int(math.sqrt(shared_kb * 1024 / (4 if gs.qd_float == qd.f32 else 8))) // 32  # 估算可用 warp 数
            config.enable_tiled_cholesky_mass_matrix = 8 <= max_dofs <= max_warps * 32 and self.n_envs <= 16384  # 按条件启用分块质量矩阵
            config.tiled_n_dofs_per_entity = min(max(math.ceil(max_dofs / 32), 1), max_warps) * 32  # 设定每实体分块自由度

    def initialize_fields(self):  # 包装后的实体字段初始化
        original_fields()  # 先执行原始初始化
        collision_inputs = _collision_filter_inputs(self)  # 记录修补前碰撞过滤输入
        for name, (starts, ends) in plan["spans"].items():  # 遍历各类区间
            getattr(self.entities_info, name + "_start").from_numpy(starts)  # 写入新的起始索引
            getattr(self.entities_info, name + "_end").from_numpy(ends)  # 写入新的结束索引
            plural = {"dof": "dofs", "link": "links", "geom": "geoms"}[name]  # 单数转复数键
            getattr(self.entities_info, "n_" + plural).from_numpy(ends - starts)  # 写入各类数量
        for info in (self.links_info, self.dofs_info):  # 处理连杆与自由度信息
            entity_ids = np.array(qd_to_numpy(info.entity_idx), copy=True)  # 读取实体索引
            info.entity_idx.from_numpy(plan["owners"][entity_ids].astype(entity_ids.dtype))  # 重写为物理归属索引
        # Imported MuJoCo weights describe the separate pre-attachment models.
        # Recompute every affected link and DOF using native undamped inertia.
        # 中文释义：导入的 MuJoCo 权重描述的是附着前的独立模型；用原生无阻尼惯量重算每个受影响连杆与自由度。
        for name, info in (("link", self.links_info), ("dof", self.dofs_info)):  # 遍历连杆/自由度信息
            weights = np.array(qd_to_numpy(info.invweight), copy=True)  # 读取逆权重
            starts, ends = plan["spans"][name]  # 取对应区间
            for group in plan["groups"]:  # 遍历分组
                weights[starts[group[0]]:ends[group[0]]] = -1  # 受影响区间标记为 -1（需重算）
            info.invweight.from_numpy(weights)  # 写回逆权重
        # Native per-entity FK/IK dispatch also needs the physical tree owner.  # 原生每实体 FK/IK 分发也需要物理树归属
        for i, entity in enumerate(self.entities):  # 遍历实体
            if plan["owners"][i] != i:  # 若归属被改写
                entity._idx_in_solver = int(plan["owners"][i])  # 更新实体在求解器中的索引
                for link in entity.links:  # 遍历实体连杆
                    link._entity_idx_in_solver = int(plan["owners"][i])  # 更新连杆的实体求解器索引
        public_unchanged = all(  # 校验公开区间属性未变
            all(getattr(entity, key) == value for key, value in before.items())
            for entity, before in zip(self.entities, plan["public_ranges"])
        )
        collision_unchanged = _collision_filter_inputs(self) == collision_inputs  # 校验碰撞过滤输入未变
        if not public_unchanged or not collision_unchanged:  # 任一发生变化
            raise RuntimeError("Attached dynamics unexpectedly changed public ranges or collision filtering")  # 报错
        self._dexsuite_attached_dynamics_audit = {  # 记录审计信息
            "genesis_version": gs.__version__,  # Genesis 版本
            "groups": plan["groups"],  # 分组
            "owners": plan["owners"].tolist(),  # 归属数组
            "runtime_spans": {name: {"start": a.tolist(), "end": b.tolist()} for name, (a, b) in plan["spans"].items()},  # 运行时区间
            "public_ranges_preserved": public_unchanged,  # 公开区间是否保留
            "collision_filter_inputs_preserved": collision_unchanged,  # 碰撞输入是否保留
            "max_n_dofs_per_entity": self._static_rigid_sim_config.max_n_dofs_per_entity,  # 每实体最大自由度
            "tiled_n_dofs_per_entity": self._static_rigid_sim_config.tiled_n_dofs_per_entity,  # 每实体分块自由度
        }

    solver._build_static_config = MethodType(configure, solver)  # 绑定配置构建方法
    solver._init_entity_fields = MethodType(initialize_fields, solver)  # 绑定字段初始化方法
    solver._dexsuite_attached_dynamics_prepared = True  # 标记已准备
    return True  # 返回 True
