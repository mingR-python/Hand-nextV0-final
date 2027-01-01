"""Validate controller configuration values consistently.

The helpers coerce accepted numeric values to Python scalars and raise explicit
errors with the controller name included. Numeric controller gains and limits
are finite values in controller-native units.
"""  # 中文释义：统一校验控制器配置值；助手函数将数值转为 Python 标量并在报错中包含控制器名

from __future__ import annotations  # 启用延迟注解求值，允许前向引用类型

import math  # 数学函数库，用于 isfinite 等数值判断
import numbers  # 数字抽象基类，用于判断对象是否为实数
from typing import TYPE_CHECKING, TypeVar  # TYPE_CHECKING 用于仅类型检查的导入；TypeVar 定义泛型类型变量

if TYPE_CHECKING:  # 仅类型检查阶段生效，运行时不执行
    from collections.abc import Sequence  # 仅在类型检查时导入序列抽象基类，用于类型标注

T = TypeVar("T")  # 定义泛型类型变量 T，用于 require_choice 的返回值类型


def require_bool(controller_name: str, name: str, value: bool | None) -> bool:  # 校验并返回必需布尔选项
    """Return a required boolean controller option.

    Args:
        controller_name: Name used in validation error messages.
        name: Option name being validated.
        value: Candidate option value.

    Returns:
        Validated boolean value.

    Raises:
        TypeError: When `value` is not a boolean.
    """  # 中文释义：返回必需的布尔型控制器选项；非布尔值抛 TypeError
    if not isinstance(value, bool):  # 若值不是布尔类型
        raise TypeError(f"{controller_name}: {name} must be a bool, got {value!r}.")  # 抛类型错误提示
    return value  # 返回校验通过的布尔值


def require_positive_float(  # 校验并返回必需有限正浮点选项
    controller_name: str,  # 用于报错消息的控制器名
    name: str,  # 被校验的选项名
    value: float | None,  # 候选选项值
) -> float:  # 返回校验后的浮点数
    """Return a required finite positive float controller option.

    Args:
        controller_name: Name used in validation error messages.
        name: Option name being validated.
        value: Candidate option value.

    Returns:
        Validated positive finite value.

    Raises:
        ValueError: When `value` is not finite or is less than or equal to zero.
    """  # 中文释义：返回必需的有限正浮点控制器选项；非有限或小于等于 0 抛 ValueError
    if not _is_finite_number(value) or float(value) <= 0.0:  # 若值不是有限数字或不大于 0
        raise ValueError(f"{controller_name}: {name} must be > 0, got {value!r}.")  # 抛出数值错误提示
    return float(value)  # 返回转为浮点数的值


def require_optional_positive_float(  # 校验并返回 None 或有限正浮点选项
    controller_name: str,  # 用于报错消息的控制器名
    name: str,  # 被校验的选项名
    value: float | None,  # 候选选项值或 None
) -> float | None:  # 返回浮点数或 None
    """Return `None` or a finite positive float controller option.

    Args:
        controller_name: Name used in validation error messages.
        name: Option name being validated.
        value: Candidate option value, or `None`.

    Returns:
        Validated positive finite value, or `None` when no value was supplied.

    Raises:
        ValueError: When `value` is not `None` and is not finite or positive.
    """  # 中文释义：返回 None 或有限正浮点选项；未提供值时返回 None
    if value is None:  # 若未提供值
        return None  # 直接返回 None
    return require_positive_float(controller_name, name, value)  # 否则按必需正浮点校验


def require_nonnegative_float(  # 校验并返回必需有限非负浮点选项
    controller_name: str,  # 用于报错消息的控制器名
    name: str,  # 被校验的选项名
    value: float | None,  # 候选选项值
) -> float:  # 返回校验后的浮点数
    """Return a required finite non-negative float controller option.

    Args:
        controller_name: Name used in validation error messages.
        name: Option name being validated.
        value: Candidate option value.

    Returns:
        Validated finite value greater than or equal to zero.

    Raises:
        ValueError: When `value` is not finite or is less than zero.
    """  # 中文释义：返回必需的有限非负浮点选项；非有限或小于 0 抛 ValueError
    if not _is_finite_number(value) or float(value) < 0.0:  # 若值不是有限数字或小于 0
        raise ValueError(f"{controller_name}: {name} must be >= 0, got {value!r}.")  # 抛出数值错误提示
    return float(value)  # 返回转为浮点数的值


def require_positive_int(  # 校验并返回必需正整数选项
    controller_name: str,  # 用于报错消息的控制器名
    name: str,  # 被校验的选项名
    value: int | None,  # 候选选项值
) -> int:  # 返回校验后的整数
    """Return a required positive integer controller option.

    Args:
        controller_name: Name used in validation error messages.
        name: Option name being validated.
        value: Candidate option value.

    Returns:
        Validated positive integer value.

    Raises:
        ValueError: When `value` is not a positive integer.
    """  # 中文释义：返回必需的正整数选项；非正整数抛 ValueError
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:  # 若为布尔、非整数或小于等于 0
        raise ValueError(  # 抛出数值错误
            f"{controller_name}: {name} must be a positive int, got {value!r}.",  # 错误消息：必须为正整数
        )  # 结束 ValueError 构造
    return int(value)  # 返回转为整数的值


def require_optional_positive_int(  # 校验并返回 None 或正整数选项
    controller_name: str,  # 用于报错消息的控制器名
    name: str,  # 被校验的选项名
    value: int | None,  # 候选选项值或 None
) -> int | None:  # 返回整数或 None
    """Return `None` or a positive integer controller option.

    Args:
        controller_name: Name used in validation error messages.
        name: Option name being validated.
        value: Candidate option value, or `None`.

    Returns:
        Validated positive integer value, or `None` when no value was supplied.

    Raises:
        ValueError: When `value` is not `None` and is not a positive integer.
    """  # 中文释义：返回 None 或正整数选项；未提供值时返回 None
    if value is None:  # 若未提供值
        return None  # 直接返回 None
    return require_positive_int(controller_name, name, value)  # 否则按必需正整数校验


def require_limit_gain(controller_name: str, value: float) -> float:  # 校验并返回 (0, 1] 区间增益
    """Return a configuration-limit gain in the interval `(0, 1]`.

    Args:
        controller_name: Name used in validation error messages.
        value: Candidate gain value.

    Returns:
        Validated gain.

    Raises:
        ValueError: When `value` is not finite or outside `(0, 1]`.
    """  # 中文释义：返回区间 (0, 1] 内的配置限位增益；越界抛 ValueError
    if not _is_finite_number(value) or not (0.0 < float(value) <= 1.0):  # 若非有限数字或不在 (0, 1] 区间
        raise ValueError(  # 抛出数值错误
            f"{controller_name}: configuration_limit_gain must be in (0, 1], "  # 错误消息：增益须在 (0, 1]
            f"got {value!r}.",  # 错误消息：附带实际值
        )  # 结束 ValueError 构造
    return float(value)  # 返回转为浮点数的增益


def require_choice(controller_name: str, name: str, value: T, choices: set[T]) -> T:  # 校验值属于允许选项
    """Return a value if it is one of the allowed choices.

    Args:
        controller_name: Name used in validation error messages.
        name: Option name being validated.
        value: Candidate option value.
        choices: Allowed values for the option.

    Returns:
        Original value when it belongs to `choices`.

    Raises:
        ValueError: When `value` is not in `choices`.
    """  # 中文释义：若值属于允许的选项集合则原样返回；否则抛 ValueError
    if value not in choices:  # 若值不在允许选项集合中
        allowed = ", ".join(repr(choice) for choice in sorted(choices))  # 拼接所有允许选项的描述
        raise ValueError(f"{controller_name}: {name} must be one of {allowed}.")  # 抛出错误提示允许值
    return value  # 返回校验通过的值


def require_positive_vector(  # 校验并返回有限正向量选项
    controller_name: str,  # 用于报错消息的控制器名
    name: str,  # 被校验的选项名
    value: Sequence[float] | None,  # 候选数值序列
    *,  # 其后的参数必须用关键字传入
    length: int,  # 要求的元素个数
) -> tuple[float, ...]:  # 返回浮点元组
    """Return a finite positive vector controller option.

    Args:
        controller_name: Name used in validation error messages.
        name: Option name being validated.
        value: Candidate sequence of numeric entries.
        length: Required number of entries.

    Returns:
        Tuple containing `length` positive finite values.

    Raises:
        ValueError: When `value` is missing, has the wrong length, or contains non-positive or non-finite entries.
    """  # 中文释义：返回有限正向量选项；缺失、长度不符或含非法项时抛 ValueError
    if value is None:  # 若未提供值
        raise ValueError(f"{controller_name}: {name} is required.")  # 报错：该选项必填
    try:  # 尝试将每个元素转为浮点数
        vector = tuple(float(entry) for entry in value)  # 生成浮点元组
    except TypeError as exc:  # 转换失败（元素不可转浮点）时捕获
        raise ValueError(  # 抛出数值错误
            f"{controller_name}: {name} must be a length-{length} sequence.",  # 错误消息：必须是定长序列
        ) from exc  # 保留原始异常链

    if len(vector) != length:  # 若长度不符合要求
        raise ValueError(  # 抛出数值错误
            f"{controller_name}: {name} must be a length-{length} sequence.",  # 错误消息：必须是定长序列
        )  # 结束 ValueError 构造
    if not all(math.isfinite(entry) and entry > 0.0 for entry in vector):  # 若存在非有限或非正元素
        raise ValueError(  # 抛出数值错误
            f"{controller_name}: {name} entries must be finite and > 0.",  # 错误消息：元素须有限且为正
        )  # 结束 ValueError 构造
    return vector  # 返回校验通过的浮点元组


def normalize_pose_backend(controller_name: str, backend: str) -> str:  # 规范化位姿控制器后端名
    """Normalize a pose-controller backend name.

    Args:
        controller_name: Name used in validation error messages.
        backend: Backend name or supported alias.

    Returns:
        Canonical backend key.

    Raises:
        ValueError: When `backend` is not a supported pose backend.
    """  # 中文释义：规范化位姿控制器后端名；返回规范键，不支持时抛 ValueError
    key = str(backend).strip().lower()  # 去除首尾空白并转为小写
    aliases = {  # 后端别名到规范键的映射
        "mink": "mink",  # mink 别名映射到 mink
        "genesis": "genesis_internal",  # genesis 别名映射到 genesis_internal
        "genesis_ik": "genesis_internal",  # genesis_ik 别名映射到 genesis_internal
        "genesis_internal": "genesis_internal",  # genesis_internal 自身映射
        "internal": "genesis_internal",  # internal 别名映射到 genesis_internal
    }  # 结束别名映射表构造
    if key not in aliases:  # 若键不在别名表中
        raise ValueError(  # 抛出数值错误
            f"{controller_name}: backend must be one of 'mink' or 'genesis_internal'.",  # 错误消息：后端必须为二者之一
        )  # 结束 ValueError 构造
    return aliases[key]  # 返回规范后端键


def _is_finite_number(value: object) -> bool:  # 判断值是否为有限实数
    return (  # 返回：值是否为有限实数（且非布尔）
        isinstance(value, numbers.Real)  # 判断是否为实数类型
        and not isinstance(value, bool)  # 排除布尔值（布尔是 int 子类）
        and math.isfinite(float(value))  # 判断转为浮点后是否有限
    )  # 结束有限实数判断表达式
