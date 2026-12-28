"""Create robot controllers from configuration objects.

Controller modules are imported lazily so registration only happens when a
specific controller name is requested. Configuration dictionaries are validated
against constructor keyword parameters before instantiation.
"""  # 中文释义：从配置对象创建机器人控制器；控制器模块按需惰性导入，仅在请求特定名称时注册，并在实例化前校验配置字典

from __future__ import annotations  # 启用延迟注解求值，允许前向引用类型

import inspect  # 用于反射读取函数/类签名
from importlib import import_module  # 用于按模块名动态导入
from typing import Any, Protocol  # Any 表示任意类型；Protocol 用于定义结构类型协议

from dexsuite.core.registry import CONTROLLER_REG  # 导入控制器注册表（名称到类的映射）

__all__ = ["make"]  # 声明本包对外暴露的公共接口

class _ControllerConfig(Protocol):  # 定义控制器配置对象需满足的结构协议
    name: str  # 协议字段：控制器名称（字符串）
    config: dict[str, Any]  # 协议字段：控制器配置字典（键为字符串，值为任意类型）


def _lazy_ensure(key: str) -> None:  # 惰性导入并确保指定控制器已注册
    """Import and register a controller module when needed.

    Args:
        key: The name of the controller to load.

    Raises:
        KeyError: If the controller module cannot be found or if the module
            is found but does not register the controller.
    """  # 中文释义：需要时导入并注册控制器模块；找不到模块或模块未注册时抛 KeyError
    if key not in CONTROLLER_REG:  # 若该控制器尚未注册
        try:  # 尝试动态导入对应控制器模块
            import_module(f"{__name__}.{key}")  # 按“当前包名.控制器名”导入子模块
        except ModuleNotFoundError as e:  # 模块不存在时捕获异常
            raise KeyError(  # 抛出 KeyError，提示未知控制器
                f"unknown controller '{key}' (no module {__name__}.{key})",  # 错误消息：无对应模块
            ) from e  # 保留原始异常链
        if key not in CONTROLLER_REG:  # 模块导入成功但未注册该控制器
            raise KeyError(  # 抛出 KeyError，提示模块存在但未注册
                f"unknown controller '{key}' (module imported but not registered)",  # 错误消息：模块已导入但未注册
            )  # 结束 KeyError 构造


def _allowed_from_init(cls: type[object]) -> set[str]:  # 提取控制器构造函数接受的配置关键字名
    """Return controller constructor keyword names accepted from config.

    Args:
        cls: The controller class to inspect.

    Returns:
        Allowed keyword argument names.
    """  # 中文释义：返回控制器构造函数允许从配置中接收的关键字参数名集合
    sig = inspect.signature(cls.__init__)  # 读取控制器类构造函数的签名
    allowed: set[str] = set()  # 初始化允许参数名集合
    for name, p in sig.parameters.items():  # 遍历签名中的每个参数
        if name in ("self", "entity", "model"):  # 跳过 self、entity、model 这些运行时注入的参数
            continue  # 继续下一个参数
        if p.kind in (  # 判断参数是否属于可接受的关键字种类
            inspect.Parameter.POSITIONAL_OR_KEYWORD,  # 位置或关键字参数
            inspect.Parameter.KEYWORD_ONLY,  # 仅关键字参数
        ):  # 结束关键字种类元组判断
            allowed.add(name)  # 加入允许集合
    return allowed  # 返回允许参数名集合


def make(  # 从配置对象创建控制器实例的工厂函数
    cfg: _ControllerConfig,  # 控制器配置对象（含 name 与 config）
    *,  # 其后的参数必须用关键字传入
    entity: object,  # 控制器要操作的仿真实体
    model: object,  # 与实体关联的机器人组件模型
    **kwargs: object,  # 预留的额外关键字参数（必须为空）
) -> Any:  # 返回实例化后的控制器对象
    """Create a controller instance from a configuration object.

    Controller modules are loaded on demand and `cfg.config` is filtered against
    the selected constructor. Extra runtime keyword arguments are rejected so
    callers cannot silently pass unused configuration.

    Args:
        cfg: Controller configuration object with `name` and `config` fields.
        entity: Simulation entity the controller will operate on.
        model: Robot component model associated with the entity.
        kwargs: Reserved for future use. Must be empty.

    Returns:
        Instantiated controller object.

    Raises:
        TypeError: When extra keyword arguments are provided, `cfg.config` is not a dictionary, or config contains unknown keys.
    """  # 中文释义：从配置对象创建控制器实例；按需加载模块、按构造函数过滤配置，拒绝多余关键字参数
    if kwargs:  # 若传入多余关键字参数
        extra = ", ".join(sorted(kwargs.keys()))  # 收集多余参数名并排序拼接
        raise TypeError(f"Unexpected keyword arguments to controllers.make(): {extra}.")  # 报错提示多余参数

    key = str(cfg.name).lower()  # 取控制器名并转小写作为注册表键
    _lazy_ensure(key)  # 惰性导入并确保控制器已注册
    cls = CONTROLLER_REG[key]  # 从注册表取出控制器类
    allowed = _allowed_from_init(cls)  # 获取该类构造函数允许的配置键

    if not isinstance(cfg.config, dict):  # 校验配置必须是字典
        raise TypeError("ControllerOptions.config must be a dict.")  # 报错：配置不是字典
    unknown = sorted(set(cfg.config) - allowed)  # 找出配置中未知的键并排序
    if unknown:  # 若存在未知键
        allowed_s = ", ".join(sorted(allowed))  # 拼接所有允许的键名
        unknown_s = ", ".join(unknown)  # 拼接所有未知的键名
        raise TypeError(  # 抛出类型错误
            f"Unknown config key(s) for controller '{key}': {unknown_s}. "  # 错误消息：列出未知键
            f"Allowed: {allowed_s}.",  # 错误消息：列出允许键
        )  # 结束 TypeError 构造
    payload: dict[str, Any] = {k: v for k, v in cfg.config.items() if k in allowed}  # 过滤配置，仅保留允许的键值

    return cls(entity=entity, model=model, **payload)  # 用过滤后的配置实例化控制器并返回
