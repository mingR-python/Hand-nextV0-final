"""Validate and normalize public `ds.make` keyword arguments."""
# 中文释义：校验并归一化公开 ds.make 的关键字参数。

from __future__ import annotations  # 启用延迟注解求值

from typing import Any  # 导入 Any 类型标注

from .camera import CamerasOptions  # 导入相机总选项类
from .layout import LayoutOptions  # 导入布局选项类
from .robot import RobotOptions  # 导入机器人选项类
from .sim import SimOptions  # 导入仿真选项类

_MAKE_ALLOWED_KEYS: frozenset[str] = frozenset(  # 允许传给 ds.make 的关键字集合
    {  # 集合开始
        "robot",  # 机器人选项对象
        "sim",  # 仿真选项对象
        "cameras",  # 相机选项
        "camera_gui",  # 相机 GUI 开关
        "gui",  # GUI 旧别名
        "layout",  # 布局选项
        "render_mode",  # 渲染模式
        "manipulator",  # 机械臂名称
        "gripper",  # 夹爪名称
        "arm_control",  # 机械臂控制器名
        "gripper_control",  # 夹爪控制器名
        "control_hz",  # 控制频率
        "performance_mode",  # 性能模式
        "n_envs",  # 并行环境数
        "modalities",  # 相机模态
        "n_env",  # 并行环境数旧别名
    },  # 最后一个键
)  # 集合结束
  # frozenset 结束

# 校验并归一化 ds.make 关键字参数
def normalize_make_options(kw_in: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize `ds.make` keyword arguments.

    Args:
        kw_in: Keyword arguments passed to `ds.make`.

    Returns:
        Normalized keyword mapping with aliases resolved.
    """
    # 中文释义：校验参数、解析别名并返回归一化后的字典。
    kw = dict(kw_in)  # 复制一份参数

    if "n_env" in kw:  # 若使用了旧别名 n_env
        if "n_envs" in kw:  # 若同时给了 n_envs
            raise TypeError("ds.make() got both 'n_env' and 'n_envs'; use only one.")  # 报重复参数错误
        kw["n_envs"] = kw.pop("n_env")  # 把 n_env 改名为 n_envs
    if "gui" in kw:  # 若使用了旧别名 gui
        if "camera_gui" in kw:  # 若同时给了 camera_gui
            raise TypeError(  # 构造错误信息
                "ds.make() got both 'gui' and 'camera_gui'; use only one.",  # 错误信息：重复参数
            )  # 结束 raise
        kw["camera_gui"] = kw.pop("gui")  # 把 gui 改名为 camera_gui

    unknown = set(kw) - set(_MAKE_ALLOWED_KEYS)  # 找出不认识的键
    if unknown:  # 若存在未知键
        unknown_s = ", ".join(sorted(unknown))  # 拼接未知键名
        allowed_s = ", ".join(sorted(k for k in _MAKE_ALLOWED_KEYS if k != "n_env"))  # 拼接允许键名（不含旧别名）
        raise TypeError(  # 构造错误信息
            f"ds.make() got unexpected keyword argument(s): {unknown_s}. "  # 错误信息第一行
            f"Allowed: {allowed_s}.",  # 错误信息第二行
        )  # 结束 raise

    if "cameras" in kw and isinstance(kw["cameras"], str):  # 若相机参数是单个字符串
        kw["cameras"] = (kw["cameras"],)  # 包装为单元素元组
    if "modalities" in kw and isinstance(kw["modalities"], str):  # 若模态参数是单个字符串
        kw["modalities"] = (kw["modalities"],)  # 包装为单元素元组

    _validate_make_inputs(kw)  # 校验各类参数
    _validate_direct_robot_inputs(kw)  # 校验直接机器人参数
    return kw  # 返回归一化后的字典


def _validate_make_inputs(kw: dict[str, Any]) -> None:  # 集中校验所有 ds.make 输入
    _validate_layout_input(kw)  # 校验布局参数
    _validate_cameras_input(kw)  # 校验相机参数
    _validate_camera_gui_input(kw)  # 校验相机 GUI 参数
    _validate_modalities_input(kw)  # 校验模态参数
    _validate_robot_input_exclusivity(kw)  # 校验机器人与直接参数互斥
    _validate_sim_input_exclusivity(kw)  # 校验仿真对象与直接参数互斥
    _validate_scalar_inputs(kw)  # 校验标量参数


def _validate_layout_input(kw: dict[str, Any]) -> None:  # 校验布局参数类型
    layout = kw.get("layout")  # 读取布局参数
    if layout is not None and not isinstance(layout, (LayoutOptions, str)):  # 若布局既非 None 也非选项/字符串
        raise TypeError("layout must be a preset string, LayoutOptions, or None.")  # 报类型错误


def _validate_cameras_input(kw: dict[str, Any]) -> None:  # 校验相机参数类型
    cameras = kw.get("cameras")  # 读取相机参数
    if cameras is not None and not isinstance(cameras, (CamerasOptions, tuple, list)):  # 若相机类型非法
        raise TypeError(  # 构造错误信息
            "cameras must be CamerasOptions, a list/tuple of names, "  # 错误信息第一行
            "a single name, or None.",  # 错误信息第二行
        )  # 结束 raise
    if isinstance(cameras, (tuple, list)):  # 若相机以序列给出
        if len(cameras) == 0:  # 若序列为空
            raise ValueError("cameras must be a non-empty list/tuple (or None).")  # 报非空错误
        invalid_camera_names = [cam for cam in cameras if not isinstance(cam, str)]  # 收集非字符串的相机名
        if invalid_camera_names:  # 若存在非法相机名
            raise TypeError("All camera names must be strings.")  # 报类型错误

    if isinstance(cameras, CamerasOptions) and kw.get("modalities") is not None:  # 若同时传了相机对象与模态参数
        raise ValueError(  # 构造错误信息
            "When passing cameras=CamerasOptions(...), set modalities on that object "  # 错误信息第一行
            "and do not pass modalities=... separately.",  # 错误信息第二行
        )  # 结束 raise


def _validate_camera_gui_input(kw: dict[str, Any]) -> None:  # 校验相机 GUI 参数
    camera_gui = kw.get("camera_gui")  # 读取相机 GUI 参数
    if camera_gui is None or isinstance(camera_gui, bool):  # 若为 None 或布尔值
        return  # 合法，直接返回
    if not isinstance(camera_gui, dict):  # 若既不是布尔也不是字典
        raise TypeError(  # 构造错误信息
            "camera_gui must be a bool, a dict of camera-name bools, or None.",  # 错误信息：类型非法
        )  # 结束 raise
    if any(not isinstance(name, str) for name in camera_gui):  # 若字典键不是字符串
        raise TypeError("camera_gui mapping keys must be strings.")  # 报键类型错误
    if any(not isinstance(enabled, bool) for enabled in camera_gui.values()):  # 若字典值不是布尔
        raise TypeError("camera_gui mapping values must be bools.")  # 报值类型错误


def _validate_modalities_input(kw: dict[str, Any]) -> None:  # 校验模态参数
    modalities = kw.get("modalities")  # 读取模态参数
    if modalities is not None and not isinstance(modalities, (tuple, list)):  # 若模态类型非法
        raise TypeError(  # 构造错误信息
            "modalities must be a list/tuple of strings or a single string.",  # 错误信息：须为列表/元组或字符串
        )  # 结束 raise
    if isinstance(modalities, (tuple, list)):  # 若模态以序列给出
        invalid_modalities = [  # 收集非字符串的模态
            modality for modality in modalities if not isinstance(modality, str)  # 列表推导条件
        ]  # 列表推导结束
        if invalid_modalities:  # 若存在非法模态
            raise TypeError("All modalities entries must be strings.")  # 报类型错误


def _validate_robot_input_exclusivity(kw: dict[str, Any]) -> None:  # 校验机器人对象与直接参数的互斥
    robot = kw.get("robot")  # 读取机器人参数
    if not isinstance(robot, RobotOptions):  # 若非机器人选项对象
        return  # 无需校验，返回

    direct_robot_keys = (  # 与机器人对象冲突的直接参数键
        "manipulator",  # 机械臂名称
        "gripper",  # 夹爪名称
        "arm_control",  # 机械臂控制器名
        "gripper_control",  # 夹爪控制器名
    )  # 元组结束
    conflicting_robot_keys = [  # 找出实际传入的冲突键
        key for key in direct_robot_keys if kw.get(key) is not None  # 列表推导条件
    ]  # 列表推导结束
    if conflicting_robot_keys:  # 若存在冲突键
        raise ValueError(  # 构造错误信息
            "Provide either 'robot=RobotOptions(...)' or the direct robot keys "  # 错误信息第一行
            f"{conflicting_robot_keys} - not both.",  # 错误信息第二行
        )  # 结束 raise
    if isinstance(kw.get("layout"), str):  # 若同时把布局传成字符串
        raise TypeError(  # 构造错误信息
            "When passing robot=RobotOptions(...), do not pass layout as a string. "  # 错误信息第一行
            "Set robot.layout.preset or pass layout=LayoutOptions(...) instead.",  # 错误信息第二行
        )  # 结束 raise


def _validate_sim_input_exclusivity(kw: dict[str, Any]) -> None:  # 校验仿真对象与直接参数的互斥
    sim = kw.get("sim")  # 读取仿真参数
    if not isinstance(sim, SimOptions):  # 若非仿真选项对象
        return  # 无需校验，返回

    direct_sim_keys = ("control_hz", "performance_mode", "n_envs")  # 与仿真对象冲突的直接参数键
    conflicting_sim_keys = [key for key in direct_sim_keys if kw.get(key) is not None]  # 找出实际传入的冲突键
    if conflicting_sim_keys:  # 若存在冲突键
        raise ValueError(  # 构造错误信息
            "Provide either 'sim=SimOptions(...)' or the direct sim keys "  # 错误信息第一行
            f"{conflicting_sim_keys} - not both.",  # 错误信息第二行
        )  # 结束 raise


def _validate_scalar_inputs(kw: dict[str, Any]) -> None:  # 校验标量参数
    _coerce_positive_int_field(kw, "control_hz")  # 校验并归一化控制频率
    _coerce_positive_int_field(kw, "n_envs")  # 校验并归一化环境数
    if kw.get("performance_mode") is not None and not isinstance(  # 若性能模式不是布尔
        kw["performance_mode"],  # 取值
        bool,  # 期望类型
    ):  # 条件结束
        raise TypeError("performance_mode must be a bool.")  # 报类型错误

    render_mode = kw.get("render_mode")  # 读取渲染模式
    if render_mode is not None and not isinstance(render_mode, str):  # 若渲染模式不是字符串
        raise TypeError("render_mode must be a string or None.")  # 报类型错误
    if render_mode is not None and render_mode not in ("human", "rgb_array"):  # 若渲染模式取值非法
        raise ValueError("render_mode must be 'human', 'rgb_array', or None.")  # 报取值错误


def _coerce_positive_int_field(kw: dict[str, Any], name: str) -> None:  # 把字段强制转换为正整数
    if name not in kw or kw[name] is None:  # 字段未出现或为 None 时
        return  # 直接返回
    value = kw[name]  # 取出字段值
    if isinstance(value, bool):  # 布尔不是合法整数
        raise TypeError(f"{name} must be an int, not a bool.")  # 报类型错误
    if isinstance(value, float) and not value.is_integer():  # 若浮点数不是整数值
        raise TypeError(f"{name} must be an integer value, got {value!r}.")  # 报类型错误
    try:  # 尝试转换
        int_value = int(value)  # 转为整数
    except (TypeError, ValueError) as exc:  # 捕获转换异常
        raise TypeError(f"{name} must be an int, got {type(value)}.") from exc  # 报类型错误并保留原因
    if int_value <= 0:  # 若整数非正
        raise ValueError(f"{name} must be > 0, got {int_value}.")  # 报取值错误
    kw[name] = int_value  # 写回归一化后的整数


def _validate_direct_robot_inputs(kw: dict[str, Any]) -> None:  # 校验直接机器人参数
    _validate_manipulator_input(kw.get("manipulator"))  # 校验机械臂参数
    _validate_gripper_input(kw.get("gripper"))  # 校验夹爪参数
    for name in ("arm_control", "gripper_control"):  # 遍历控制器名参数
        if kw.get(name) is not None and not isinstance(kw[name], str):  # 若非 None 且不是字符串
            raise TypeError(f"{name} must be a string or None.")  # 报类型错误


def _validate_manipulator_input(manipulator: Any) -> None:  # 校验机械臂参数
    if manipulator is None:  # None 合法
        return  # 返回
    if isinstance(manipulator, str):  # 字符串合法
        return  # 返回
    if isinstance(manipulator, (tuple, list)):  # 若为序列
        if len(manipulator) not in (1, 2):  # 长度须为 1 或 2
            raise ValueError(  # 构造错误信息
                "manipulator must be a string (single) or a length-2 pair "  # 错误信息第一行
                "(bimanual).",  # 错误信息第二行
            )  # 结束 raise
        invalid_manipulator_names = [  # 收集非字符串的机械臂名
            name for name in manipulator if not isinstance(name, str)  # 列表推导条件
        ]  # 列表推导结束
        if invalid_manipulator_names:  # 若存在非法名称
            raise TypeError("manipulator entries must be strings.")  # 报类型错误
        return  # 返回
    raise TypeError(  # 构造错误信息
        "manipulator must be a string or a length-2 tuple/list of strings.",  # 错误信息：类型非法
    )  # 结束 raise


def _validate_gripper_input(gripper: Any) -> None:  # 校验夹爪参数
    if gripper is None:  # None 合法
        return  # 返回
    if isinstance(gripper, str):  # 字符串合法
        return  # 返回
    if isinstance(gripper, (tuple, list)):  # 若为序列
        if len(gripper) not in (1, 2):  # 长度须为 1 或 2
            raise ValueError(  # 构造错误信息
                "gripper must be a string/None (replicated) or a length-2 "  # 错误信息第一行
                "pair for bimanual.",  # 错误信息第二行
            )  # 结束 raise
        invalid_gripper_names = [  # 收集非法夹爪名
            name for name in gripper if name is not None and not isinstance(name, str)  # 列表推导条件
        ]  # 列表推导结束
        if invalid_gripper_names:  # 若存在非法名称
            raise TypeError("gripper entries must be strings or None.")  # 报类型错误
        return  # 返回
    raise TypeError("gripper must be a string, None, or a tuple/list.")  # 报类型错误


__all__ = ["normalize_make_options"]  # 定义本模块对外公开的符号列表
