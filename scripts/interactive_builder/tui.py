"""Curses-based TUI for building DexSuite environments.

Key bindings (main screen)
--------------------------
- ↑/↓: Navigate fields
- Enter: Edit selected field
- q: Quit (keep current spec)
- Done: Finish and return spec
"""

from __future__ import annotations  # 启用延迟求值的注解

import contextlib  # 上下文工具，用于静默忽略异常
from dataclasses import replace  # 数据类替换工具，用于复制规格

if __package__:  # 以包形式导入
    from scripts.interactive_builder.defaults import default_spec  # 默认规格生成函数
    from scripts.interactive_builder.registry_scan import (  # 从注册表扫描模块导入查询函数
        available_controllers,  # 可用控制器
        available_grippers,  # 可用夹爪
        available_manipulators,  # 可用机械臂
        available_static_cameras,  # 可用静态相机预设
        available_tasks,  # 可用任务
        manipulator_infos,  # 机械臂元信息
        supported_grippers_for_manipulator,  # 查询机械臂兼容夹爪
    )
    from scripts.interactive_builder.spec import (  # 从规格模块导入类型与工具
        POSE_BACKENDS,  # 位姿后端列表
        ArmSpec,  # 单臂规格
        BuilderSpec,  # 构建器规格
        arm_backend,  # 读取当前后端
        controller_supports_backend,  # 判断是否支持切换后端
        set_arm_backend,  # 设置后端
    )
else:  # 作为独立脚本运行
    from defaults import default_spec  # 同目录默认规格函数
    from registry_scan import (  # 同目录注册表查询函数
        available_controllers,  # 可用控制器
        available_grippers,  # 可用夹爪
        available_manipulators,  # 可用机械臂
        available_static_cameras,  # 可用静态相机预设
        available_tasks,  # 可用任务
        manipulator_infos,  # 机械臂元信息
        supported_grippers_for_manipulator,  # 查询兼容夹爪
    )
    from spec import (  # 同目录规格模块
        POSE_BACKENDS,  # 位姿后端列表
        ArmSpec,  # 单臂规格
        BuilderSpec,  # 构建器规格
        arm_backend,  # 读取当前后端
        controller_supports_backend,  # 判断是否支持切换后端
        set_arm_backend,  # 设置后端
    )


def run_tui() -> BuilderSpec:  # 启动 curses 界面并返回构建器规格
    """Launch the curses UI and return a BuilderSpec."""
    try:  # 尝试导入 curses 库
        import curses  # 终端界面库
    except Exception as e:  # pragma: no cover  # 导入失败（覆盖率标记）
        raise RuntimeError(  # 抛出运行时错误
            "curses is not available on this platform; use --ui simple.",  # 提示改用简单界面
        ) from e  # 保留异常链

    spec0 = default_spec()  # 生成初始默认规格
    out: dict[str, BuilderSpec] = {"spec": spec0}  # 用字典暂存最终规格（便于闭包写回）

    def _main(stdscr) -> None:  # curses 包装函数，接收标准屏幕对象
        out["spec"] = _BuilderTUI(stdscr, spec0).run()  # 运行界面并把结果写回

    curses.wrapper(_main)  # 用 wrapper 负责初始化/恢复终端
    return out["spec"]  # 返回界面产生的规格


class _BuilderTUI:  # 交互式构建器终端界面
    def __init__(self, stdscr, spec: BuilderSpec) -> None:  # 初始化界面
        import curses  # 在构造函数内导入 curses

        self.curses = curses  # 保存 curses 模块引用
        self.stdscr = stdscr  # 保存标准屏幕对象
        self.spec = spec  # 保存当前规格

        self.tasks = available_tasks()  # 缓存可用任务
        self.manipulators = available_manipulators()  # 缓存可用机械臂
        self.grippers = available_grippers()  # 缓存可用夹爪
        self.controllers = available_controllers()  # 缓存可用控制器
        self.static_cameras = available_static_cameras()  # 缓存静态相机预设

        self.manip_kind = {i.key: i.kind for i in manipulator_infos()}  # 机械臂键到种类映射

        self._init_screen()  # 初始化屏幕设置

    # --------------------------- curses helpers ---------------------------  # 以下为 curses 辅助方法
    def _init_screen(self) -> None:  # 初始化终端屏幕与颜色
        c = self.curses  # 简写 curses 模块
        self.stdscr.nodelay(False)  # noqa: FBT003  # 关闭非阻塞读取，getch 会等待按键
        self.stdscr.keypad(True)  # noqa: FBT003  # 启用小键盘特殊键
        with contextlib.suppress(c.error):  # 忽略终端不支持时的异常
            c.curs_set(0)  # 隐藏光标
        if c.has_colors():  # 若终端支持颜色
            c.start_color()  # 初始化颜色
            c.use_default_colors()  # 使用默认背景色
            c.init_pair(1, c.COLOR_CYAN, -1)  # 颜色对 1：青色标题
            c.init_pair(2, c.COLOR_BLACK, c.COLOR_WHITE)  # 颜色对 2：黑底白字选中项
            c.init_pair(3, c.COLOR_YELLOW, -1)  # 颜色对 3：黄色提示
            c.init_pair(4, c.COLOR_RED, -1)  # 颜色对 4：红色错误/警告

    def _color(self, pair: int) -> int:  # 安全获取颜色对属性
        try:  # 尝试获取颜色对
            return self.curses.color_pair(pair)  # 返回属性值
        except self.curses.error:  # 终端不支持时
            return 0  # 回退为默认属性

    def _draw_center(self, y: int, s: str, attr: int = 0) -> None:  # 在第 y 行居中绘制文本
        _height, w = self.stdscr.getmaxyx()  # 读取屏幕宽高
        x = max(0, (w - len(s)) // 2)  # 计算居中起始列
        with contextlib.suppress(self.curses.error):  # 忽略越界等绘制异常
            self.stdscr.addstr(y, x, s[: max(0, w - 1)], attr)  # 截断文本并绘制

    def _prompt(self, prompt: str, default: str = "") -> str:  # 在底行读取一行文本输入
        c = self.curses  # 简写 curses
        h, w = self.stdscr.getmaxyx()  # 读取屏幕宽高
        y = h - 2  # 在倒数第二行显示输入
        self.stdscr.move(y, 0)  # 移动到输入行首
        self.stdscr.clrtoeol()  # 清除该行
        s = f"{prompt} [{default}]: "  # 构造提示文本
        self.stdscr.addstr(y, 0, s[: max(0, w - 1)], self._color(3))  # 绘制提示
        self.stdscr.refresh()  # 刷新显示

        c.echo()  # 开启回显
        try:  # 确保输入后关闭回显
            raw = self.stdscr.getstr(y, min(len(s), w - 1)).decode(  # 读取输入并解码
                "utf-8",  # 按 UTF-8 解码
                errors="ignore",  # 忽略非法字节
            )
        finally:  # 无论是否异常
            c.noecho()  # 关闭回显
        raw = raw.strip()  # 去掉首尾空白
        return default if raw == "" else raw  # 空输入返回默认值

    def _select_one(self, title: str, options: list[str], current: str | None) -> str:  # 单选菜单
        c = self.curses  # 简写 curses
        idx = 0  # 选中索引
        if current in options:  # 若当前值在候选中
            idx = options.index(current)  # 定位到当前值
        while True:  # 循环直到确认或取消
            self.stdscr.clear()  # 清屏
            self._draw_center(0, title, self._color(1))  # 绘制标题
            self._draw_center(  # 绘制操作提示
                1,  # 第 1 行
                "↑/↓ navigate | Enter select | q cancel",  # 操作说明
                self._color(3),  # 提示颜色
            )

            h, w = self.stdscr.getmaxyx()  # 读取屏幕宽高
            top = 3  # 列表起始行
            view_h = max(1, h - top - 2)  # 可见行数
            start = max(0, idx - view_h // 2)  # 视图起始索引（尽量使选中项居中）
            end = min(len(options), start + view_h)  # 视图结束索引
            start = max(0, end - view_h)  # 再次校正起始索引

            for row, opt_i in enumerate(range(start, end), start=top):  # 绘制可见选项
                opt = options[opt_i]  # 当前选项文本
                attr = self._color(2) if opt_i == idx else 0  # 选中项高亮
                self.stdscr.addstr(row, 2, opt[: max(0, w - 4)], attr)  # 截断并绘制

            self.stdscr.refresh()  # 刷新显示
            k = self.stdscr.getch()  # 读取按键
            if k in (ord("q"), 27):  # q 或 ESC 取消
                return current if current is not None else options[0]  # 返回当前值或首项
            if k in (c.KEY_UP, ord("k")):  # 上移
                idx = (idx - 1) % len(options)  # 循环上移
            elif k in (c.KEY_DOWN, ord("j")):  # 下移
                idx = (idx + 1) % len(options)  # 循环下移
            elif k in (c.KEY_ENTER, 10, 13):  # 回车确认
                return options[idx]  # 返回选中项

    def _select_multi(  # 多选菜单
        self,  # 实例
        title: str,  # 标题
        options: list[str],  # 候选列表
        selected: set[str],  # 已选集合
    ) -> set[str]:  # 返回选择结果
        c = self.curses  # 简写 curses
        idx = 0  # 选中索引
        selected = set(selected)  # 复制集合避免修改调用方数据
        while True:  # 循环直到确认或取消
            self.stdscr.clear()  # 清屏
            self._draw_center(0, title, self._color(1))  # 绘制标题
            self._draw_center(  # 绘制操作提示
                1,  # 第 1 行
                "↑/↓ navigate | Space toggle | Enter done | q cancel",  # 操作说明
                self._color(3),  # 提示颜色
            )

            h, w = self.stdscr.getmaxyx()  # 读取屏幕宽高
            top = 3  # 列表起始行
            view_h = max(1, h - top - 2)  # 可见行数
            start = max(0, idx - view_h // 2)  # 视图起始索引
            end = min(len(options), start + view_h)  # 视图结束索引
            start = max(0, end - view_h)  # 校正起始索引

            for row, opt_i in enumerate(range(start, end), start=top):  # 绘制可见选项
                opt = options[opt_i]  # 选项文本
                mark = "[x]" if opt in selected else "[ ]"  # 选中标记
                line = f"{mark} {opt}"  # 带标记的整行
                attr = self._color(2) if opt_i == idx else 0  # 当前项高亮
                self.stdscr.addstr(row, 2, line[: max(0, w - 4)], attr)  # 截断并绘制

            self.stdscr.refresh()  # 刷新显示
            k = self.stdscr.getch()  # 读取按键
            if k in (ord("q"), 27):  # q 或 ESC 取消
                return selected  # 返回当前选择
            if k in (c.KEY_UP, ord("k")):  # 上移
                idx = (idx - 1) % len(options)  # 循环上移
            elif k in (c.KEY_DOWN, ord("j")):  # 下移
                idx = (idx + 1) % len(options)  # 循环下移
            elif k == ord(" "):  # 空格切换选中
                opt = options[idx]  # 当前项
                if opt in selected:  # 已选中
                    selected.remove(opt)  # 取消选择
                else:  # 未选中
                    selected.add(opt)  # 加入选择
            elif k in (c.KEY_ENTER, 10, 13):  # 回车确认
                return selected  # 返回选择结果

    # ------------------------------ edits ------------------------------  # 以下为各字段编辑方法
    def _ensure_arms(self) -> None:  # 确保规格中存在对应臂配置
        if self.spec.type_of_robot == "single":  # 单臂模式
            if self.spec.single is None:  # 缺少单臂配置
                self.spec.single = ArmSpec(  # 创建默认单臂配置
                    manipulator="franka",  # 机械臂 Franka
                    gripper="robotiq",  # 夹爪 Robotiq
                    arm_control="osc_pose",  # 臂控制器 OSC 位姿
                    gripper_control="joint_position",  # 夹爪控制器关节位置
                )
        else:  # 双臂模式
            if self.spec.left is None or self.spec.right is None:  # 缺少任一臂
                base = self.spec.single or ArmSpec(  # 以单臂配置或默认配置为模板
                    manipulator="franka",  # 机械臂 Franka
                    gripper="robotiq",  # 夹爪 Robotiq
                    arm_control="osc_pose",  # 臂控制器
                    gripper_control="joint_position",  # 夹爪控制器
                )
                self.spec.left = replace(base)  # 复制模板给左臂
                self.spec.right = replace(base)  # 复制模板给右臂
            self.spec.single = None  # 双臂模式清空单臂字段

    def _edit_task(self) -> None:  # 编辑任务
        if not self.tasks:  # 无可用任务
            return  # 直接返回
        self.spec.task = self._select_one("Select Task", self.tasks, self.spec.task)  # 单选任务

    def _edit_robot_type(self) -> None:  # 编辑机器人类型
        chosen = self._select_one(  # 选择单臂/双臂
            "Select Robot Type",  # 标题
            ["single", "bimanual"],  # 候选
            self.spec.type_of_robot,  # 当前值
        )
        self.spec.type_of_robot = chosen  # type: ignore[assignment]  # 写回类型（类型检查忽略）
        if self.spec.type_of_robot == "single":  # 单臂
            self.spec.layout_preset = None  # 清空布局预设
        elif not self.spec.layout_preset:  # 双臂且无布局预设
            self.spec.layout_preset = "side_by_side"  # 使用并排布局
        self._ensure_arms()  # 确保对应臂配置存在

    def _edit_manipulator(self, arm: str) -> None:  # 编辑指定臂的机械臂型号
        self._ensure_arms()  # 确保臂配置存在
        a = self._get_arm(arm)  # 取目标臂
        if not self.manipulators:  # 无可用机械臂
            return  # 返回
        prev = a.manipulator  # 记录原机械臂
        a.manipulator = self._select_one(  # 选择机械臂
            f"Select {arm} manipulator",  # 标题
            self.manipulators,  # 候选
            a.manipulator,  # 当前值
        )
        if self.manip_kind.get(a.manipulator) == "integrated":  # 集成式自带夹爪
            a.gripper = None  # 清空夹爪
            return  # 返回
        # If we changed manipulators, ensure the gripper still makes sense.  # 更换机械臂后确保夹爪仍兼容
        if a.manipulator != prev:  # 机械臂确实改变
            supported = supported_grippers_for_manipulator(a.manipulator)  # 查询兼容夹爪
            if supported and a.gripper not in supported:  # 当前夹爪不兼容
                a.gripper = supported[0]  # 换为第一个兼容夹爪

    def _edit_gripper(self, arm: str) -> None:  # 编辑指定臂的夹爪
        self._ensure_arms()  # 确保臂配置存在
        a = self._get_arm(arm)  # 取目标臂
        if self.manip_kind.get(a.manipulator) == "integrated":  # 集成式机械臂
            a.gripper = None  # 清空夹爪
            return  # 返回
        supported = supported_grippers_for_manipulator(a.manipulator)  # 查询兼容夹爪
        options = supported if supported else self.grippers  # 优先兼容列表
        if not options:  # 无候选
            return  # 返回
        a.gripper = self._select_one(f"Select {arm} gripper", options, a.gripper)  # 选择夹爪

    def _edit_arm_ctrl(self, arm: str) -> None:  # 编辑机械臂控制器
        self._ensure_arms()  # 确保臂配置存在
        a = self._get_arm(arm)  # 取目标臂
        if not self.controllers:  # 无可用控制器
            return  # 返回
        prev = a.arm_control  # 记录原控制器
        a.arm_control = self._select_one(  # 选择控制器
            f"Select {arm} arm controller",  # 标题
            self.controllers,  # 候选
            a.arm_control,  # 当前值
        )
        if a.arm_control != prev:  # 控制器已更换
            a.arm_control_config.clear()  # 清空旧配置
            set_arm_backend(a, POSE_BACKENDS[0])  # 重置为默认后端

    def _edit_arm_backend(self, arm: str) -> None:  # 编辑机械臂控制后端
        self._ensure_arms()  # 确保臂配置存在
        a = self._get_arm(arm)  # 取目标臂
        if not controller_supports_backend(a.arm_control):  # 控制器不支持切换
            set_arm_backend(a, POSE_BACKENDS[0])  # 固定为默认后端
            return  # 返回
        chosen = self._select_one(  # 选择后端
            f"Select {arm} arm controller backend",  # 标题
            list(POSE_BACKENDS),  # 候选后端
            arm_backend(a),  # 当前后端
        )
        set_arm_backend(a, chosen)  # 写入所选后端

    def _edit_grip_ctrl(self, arm: str) -> None:  # 编辑夹爪控制器
        self._ensure_arms()  # 确保臂配置存在
        a = self._get_arm(arm)  # 取目标臂
        options = [c for c in self.controllers if c.startswith("joint_")]  # 只取关节类控制器
        if not options:  # 无候选
            return  # 返回
        cur = a.gripper_control or options[0]  # 当前值或首项
        prev = a.gripper_control  # 记录原夹爪控制器
        a.gripper_control = self._select_one(  # 选择夹爪控制器
            f"Select {arm} gripper controller",  # 标题
            options,  # 候选
            cur,  # 当前值
        )
        if a.gripper_control != prev:  # 控制器已更换
            a.gripper_control_config.clear()  # 清空旧配置

    def _edit_layout_preset(self) -> None:  # 编辑双臂布局预设
        if self.spec.type_of_robot != "bimanual":  # 非双臂
            return  # 返回
        # Keep it simple: offer the built-in layouts from layouts/defaults.yaml.  # 提供内置布局预设
        presets = ["side_by_side", "face_to_face", "right_angle"]  # 内置布局选项
        cur = self.spec.layout_preset or "side_by_side"  # 当前或默认布局
        chosen = self._select_one("Select bimanual layout preset", presets, cur)  # 选择布局
        self.spec.layout_preset = chosen  # 写回布局

    def _edit_int(self, field: str, *, lo: int = 1, hi: int = 10_000) -> None:  # 编辑整数字段并限幅
        cur = getattr(self.spec, field)  # 读取当前值
        raw = self._prompt(f"{field}", str(cur))  # 提示输入
        try:  # 尝试解析整数
            v = int(raw)  # 转整数
        except ValueError:  # 非法输入
            return  # 保持原值
        v = max(lo, min(hi, v))  # 限幅到 [lo, hi]
        setattr(self.spec, field, v)  # 写回字段

    def _edit_bool(self, field: str) -> None:  # 编辑布尔字段
        cur = bool(getattr(self.spec, field))  # 读取当前值
        raw = self._prompt(f"{field} (0/1)", "1" if cur else "0")  # 提示输入 0/1
        try:  # 尝试解析整数
            setattr(self.spec, field, bool(int(raw)))  # 转布尔写回
        except ValueError:  # 非法输入
            return  # 保持原值

    def _edit_render_mode(self) -> None:  # 编辑渲染模式
        opts = ["human", "rgb_array", "none"]  # 候选渲染模式
        cur = self.spec.render_mode or "none"  # 当前或 none
        chosen = self._select_one("Select render_mode", opts, cur)  # 选择渲染模式
        self.spec.render_mode = None if chosen == "none" else chosen  # type: ignore[assignment]  # none 映射为 None

    def _edit_input_device(self) -> None:  # 编辑输入设备
        if self.spec.type_of_robot == "bimanual":  # 双臂
            # Keep it simple for now (runner is single-arm teleop only).  # 运行器仅支持单臂遥操作
            self.spec.input_device = "none"  # 双臂强制无输入
            return  # 返回
        opts = ["keyboard", "spacemouse", "vive_controller", "vive_tracker", "none"]  # 输入设备候选
        cur = self.spec.input_device or "keyboard"  # 当前或默认键盘
        self.spec.input_device = self._select_one("Select input device", opts, cur)  # 选择输入设备

    def _edit_modalities(self) -> None:  # 编辑观测模态
        opts = ["rgb", "depth", "segmentation", "normal"]  # 模态候选
        sel = set(self.spec.modalities)  # 当前选择转为集合
        sel = self._select_multi("Select modalities (rgb required)", opts, sel)  # 多选模态
        sel.add("rgb")  # RGB 为必选
        self.spec.modalities = tuple(sorted(sel))  # 排序后转元组写回

    def _edit_cameras(self) -> None:  # 编辑相机列表（三态语义）
        # Represent cameras in 3 states:  # 相机用三种状态表示
        # - None: defaults  # None 表示默认相机
        # - []: none  # 空列表表示不用相机
        # - list: explicit  # 列表表示显式指定
        opts = ["<defaults>", "<none>", "wrist", *self.static_cameras]  # 相机候选（含默认/关闭/腕部/静态预设）
        cur = self.spec.cameras  # 当前相机配置
        if cur is None:  # 默认状态
            selected: set[str] = {"<defaults>"}  # 标记为默认
        elif len(cur) == 0:  # 关闭状态
            selected = {"<none>"}  # 标记为关闭
        else:  # 显式列表
            selected = set(cur)  # 使用现有列表

        selected = self._select_multi("Select cameras", opts, selected)  # 多选相机
        if "<defaults>" in selected:  # 选择默认
            self.spec.cameras = None  # 设为 None
            return  # 返回
        if "<none>" in selected:  # 选择关闭
            self.spec.cameras = []  # 设为空列表
            return  # 返回
        selected.discard("<defaults>")  # 去掉默认标记
        selected.discard("<none>")  # 去掉关闭标记
        self.spec.cameras = sorted(selected)  # 写回显式相机列表

    def _get_arm(self, which: str) -> ArmSpec:  # 按名称获取臂规格
        if self.spec.type_of_robot == "single":  # 单臂模式
            if self.spec.single is None:  # 缺少单臂配置
                raise ValueError("Single robot is missing its arm spec.")  # 抛出错误
            return self.spec.single  # 返回单臂配置
        if which.lower() == "left":  # 请求左臂
            if self.spec.left is None:  # 缺少左臂配置
                raise ValueError("Bimanual robot is missing its left arm spec.")  # 抛出错误
            return self.spec.left  # 返回左臂
        if which.lower() == "right":  # 请求右臂
            if self.spec.right is None:  # 缺少右臂配置
                raise ValueError("Bimanual robot is missing its right arm spec.")  # 抛出错误
            return self.spec.right  # 返回右臂
        raise ValueError(f"Unknown arm: {which!r}")  # 未知臂名报错

    # ------------------------------ main loop ------------------------------  # 以下为主循环
    def run(self) -> BuilderSpec:  # 运行主界面循环并返回规格
        self._ensure_arms()  # 确保臂配置存在
        idx = 0  # 菜单选中索引
        while True:  # 无限循环直到退出
            items = self._menu_items()  # 构建当前菜单项
            idx = min(idx, len(items) - 1)  # 防止索引越界

            self.stdscr.clear()  # 清屏
            self._draw_center(0, "DexSuite Interactive Builder", self._color(1))  # 绘制标题
            self._draw_center(1, "Enter=edit | q=quit | Done=finish", self._color(3))  # 绘制操作提示

            h, w = self.stdscr.getmaxyx()  # 读取屏幕宽高
            top = 3  # 列表起始行
            for i, (label, value, _fn) in enumerate(items):  # 逐项绘制菜单
                y = top + i  # 当前行
                if y >= h - 2:  # 超出可见区域
                    break  # 停止绘制
                line = f"{label:<20} {value}"  # 构造左对齐标签加值
                attr = self._color(2) if i == idx else 0  # 高亮选中项
                self.stdscr.addstr(y, 2, line[: max(0, w - 4)], attr)  # 截断并绘制

            self.stdscr.refresh()  # 刷新显示
            k = self.stdscr.getch()  # 读取按键
            if k in (ord("q"), 27):  # q 或 ESC 退出
                return self.spec  # 返回当前规格
            if k in (self.curses.KEY_UP, ord("k")):  # 上移
                idx = (idx - 1) % len(items)  # 循环上移
            elif k in (self.curses.KEY_DOWN, ord("j")):  # 下移
                idx = (idx + 1) % len(items)  # 循环下移
            elif k in (self.curses.KEY_ENTER, 10, 13):  # 回车执行
                _, _, fn = items[idx]  # 取出回调
                if fn is None:  # Done 项无回调
                    return self.spec  # 结束并返回规格
                fn()  # 调用编辑回调

    def _menu_items(self):  # 构建菜单项列表（标签、显示值、回调）
        cam_val = (  # 计算相机显示文本
            "default"  # 默认
            if self.spec.cameras is None  # 相机为 None
            else (  # 否则
                "none" if len(self.spec.cameras) == 0 else ",".join(self.spec.cameras)  # 空列表显示 none，否则逗号连接
            )
        )
        items: list[tuple[str, str, object]] = [  # 基础菜单项
            ("Task", self.spec.task, self._edit_task),  # 任务
            ("Robot type", self.spec.type_of_robot, self._edit_robot_type),  # 机器人类型
        ]

        if self.spec.type_of_robot == "single":  # 单臂菜单
            a = self._get_arm("single")  # 取单臂配置
            items += [  # 追加单臂相关项
                (
                    "Manipulator",  # 机械臂标签
                    a.manipulator,  # 当前型号
                    lambda: self._edit_manipulator("Single"),  # 编辑回调
                ),
                (
                    "Gripper",  # 夹爪标签
                    str(a.gripper) if a.gripper is not None else "builtin",  # 当前夹爪或内置
                    lambda: self._edit_gripper("Single"),  # 编辑回调
                ),
                ("Arm ctrl", a.arm_control, lambda: self._edit_arm_ctrl("Single")),  # 机械臂控制器
                (
                    "Arm backend",  # 后端标签
                    arm_backend(a) or "n/a",  # 当前后端或 n/a
                    lambda: self._edit_arm_backend("Single"),  # 编辑回调
                ),
                (
                    "Grip ctrl",  # 夹爪控制器标签
                    str(a.gripper_control) if a.gripper_control else "none",  # 当前值或 none
                    lambda: self._edit_grip_ctrl("Single"),  # 编辑回调
                ),
            ]
        else:  # 双臂菜单
            la = self._get_arm("left")  # 左臂配置
            ra = self._get_arm("right")  # 右臂配置
            items += [  # 追加双臂相关项
                (
                    "Layout preset",  # 布局预设标签
                    str(self.spec.layout_preset)  # 当前预设
                    if self.spec.layout_preset  # 若存在
                    else "side_by_side",  # 否则默认并排
                    self._edit_layout_preset,  # 编辑回调
                ),
                ("L manip", la.manipulator, lambda: self._edit_manipulator("Left")),  # 左臂型号
                (
                    "L gripper",  # 左夹爪标签
                    str(la.gripper) if la.gripper is not None else "builtin",  # 当前或内置
                    lambda: self._edit_gripper("Left"),  # 编辑回调
                ),
                ("L arm ctrl", la.arm_control, lambda: self._edit_arm_ctrl("Left")),  # 左臂控制器
                (
                    "L backend",  # 左后端标签
                    arm_backend(la) or "n/a",  # 当前后端
                    lambda: self._edit_arm_backend("Left"),  # 编辑回调
                ),
                (
                    "L grip ctrl",  # 左夹爪控制器标签
                    str(la.gripper_control) if la.gripper_control else "none",  # 当前值
                    lambda: self._edit_grip_ctrl("Left"),  # 编辑回调
                ),
                ("R manip", ra.manipulator, lambda: self._edit_manipulator("Right")),  # 右臂型号
                (
                    "R gripper",  # 右夹爪标签
                    str(ra.gripper) if ra.gripper is not None else "builtin",  # 当前或内置
                    lambda: self._edit_gripper("Right"),  # 编辑回调
                ),
                ("R arm ctrl", ra.arm_control, lambda: self._edit_arm_ctrl("Right")),  # 右臂控制器
                (
                    "R backend",  # 右后端标签
                    arm_backend(ra) or "n/a",  # 当前后端
                    lambda: self._edit_arm_backend("Right"),  # 编辑回调
                ),
                (
                    "R grip ctrl",  # 右夹爪控制器标签
                    str(ra.gripper_control) if ra.gripper_control else "none",  # 当前值
                    lambda: self._edit_grip_ctrl("Right"),  # 编辑回调
                ),
            ]

        items += [  # 追加通用仿真/渲染/输入项
            (
                "control_hz",  # 控制频率标签
                str(self.spec.control_hz),  # 当前值
                lambda: self._edit_int("control_hz", lo=1, hi=1000),  # 编辑回调（1~1000）
            ),
            (
                "n_envs",  # 环境数标签
                str(self.spec.n_envs),  # 当前值
                lambda: self._edit_int("n_envs", lo=1, hi=16384),  # 编辑回调（1~16384）
            ),
            (
                "perf_mode",  # 性能模式标签
                str(int(self.spec.performance_mode)),  # 当前值 0/1
                lambda: self._edit_bool("performance_mode"),  # 编辑回调
            ),
            ("input", str(self.spec.input_device), self._edit_input_device),  # 输入设备
            ("cameras", cam_val, self._edit_cameras),  # 相机
            ("modalities", ",".join(self.spec.modalities), self._edit_modalities),  # 观测模态
            (
                "render_mode",  # 渲染模式标签
                str(self.spec.render_mode) if self.spec.render_mode else "none",  # 当前值或 none
                self._edit_render_mode,  # 编辑回调
            ),
            ("Done", "", None),  # 完成项（无回调，回车即结束）
        ]
        return items  # 返回菜单项列表
