# 模块说明：提供运行时对象发现用的中心注册表与装饰器。
# 本模块暴露若干基于字典的注册表，将字符串键映射到类，用于灵活查找环境、机械臂、夹爪与控制器，
# 同时提供用于填充这些注册表的装饰器函数。
# 属性 ENV_REG 将任务名（如 'reach'）映射到环境类；MANIP_REG 将机械臂名（如 'franka'）映射到 ArmModel 类；
# GRIP_REG 将夹爪名（如 'allegro'）映射到 GripperModel 类；CONTROLLER_REG 将控制器名（如 'joint_position'）映射到控制器类。
"""Provide central registries and decorators for runtime object discovery.

This module exposes several dictionary-based registries that map string keys to
classes, allowing for flexible lookup of environments, manipulators, grippers,
and controllers. It also provides the decorator functions used to populate
these registries.

Attributes:
    ENV_REG: Maps a task name (e.g., 'reach') to an environment class.
    MANIP_REG: Maps a manipulator name (e.g., 'franka') to an ArmModel class.
    GRIP_REG: Maps a gripper name (e.g., 'allegro') to a GripperModel class.
    CONTROLLER_REG: Maps a controller name (e.g., 'joint_position') to a
        controller class.
"""

from __future__ import annotations  # 启用延迟注解求值（PEP 563）

from collections.abc import Callable  # 导入可调用对象抽象基类，用于注解装饰器返回类型
from typing import TypeVar  # 导入类型变量，用于装饰器泛型注解

T = TypeVar("T", bound=type)  # 定义类型变量 T，其上界为 type（即绑定到类本身）

ENV_REG: dict[str, type] = {}  # 环境注册表：任务名 -> 环境类（初始为空字典）
MANIP_REG: dict[str, type] = {}  # 机械臂注册表：机械臂名 -> 机械臂模型类
GRIP_REG: dict[str, type] = {}  # 夹爪注册表：夹爪名 -> 夹爪模型类
CONTROLLER_REG: dict[str, type] = {}  # 控制器注册表：控制器名 -> 控制器类


# --------------------------------------------------------------------- #
# Decorators
# --------------------------------------------------------------------- #
def register_controller(key: str) -> Callable[[T], T]:  # 控制器注册装饰器工厂，接收注册键返回装饰器
    # 说明：将控制器类装饰后加入注册表。
    # 参数 key：用于查找的、大小写不敏感的名称（如 'joint_position' 或 'cartesian_impedance'）。
    # 返回：把类加入 CONTROLLER_REG 的装饰器。
    """Decorate a controller class to add it to the registry.

    Args:
        key: The case-insensitive name used for lookup (e.g., 'joint_position' or 'cartesian_impedance').

    Returns:
        A decorator that adds the class to the CONTROLLER_REG.
    """
    key = key.lower()  # 将注册键统一转为小写以便大小写不敏感查找

    def _decorator(cls: T) -> T:  # 内层装饰器，接收被装饰的类
        CONTROLLER_REG[key] = cls  # 将该类按注册键存入控制器注册表
        cls._registry_name = key  # 在类上记录注册名，供后续按名查找使用
        return cls  # 原样返回该类（不改变类本身）

    return _decorator  # 返回内层装饰器供 @register_controller(...) 使用


def register_env(key: str) -> Callable[[T], T]:  # 环境注册装饰器工厂，接收注册键返回装饰器
    # 说明：将环境类装饰后加入注册表，使其可被创建。
    # 参数 key：大小写不敏感的任务标识（如 'reach'）。
    # 返回：把类加入 ENV_REG 的装饰器。
    """Decorate an environment class to make it available for creation.

    Args:
        key: The case-insensitive task identifier (e.g., 'reach').

    Returns:
        A decorator that adds the class to the ENV_REG.
    """
    key = key.lower()  # 将注册键统一转为小写以便大小写不敏感查找

    def _decorator(cls: T) -> T:  # 内层装饰器，接收被装饰的类
        ENV_REG[key] = cls  # 将该类按注册键存入环境注册表
        cls._registry_name = key  # 在类上记录注册名，供后续按名查找使用
        return cls  # 原样返回该类

    return _decorator  # 返回内层装饰器


def register_manipulator(key: str) -> Callable[[T], T]:  # 机械臂注册装饰器工厂，接收注册键返回装饰器
    # 说明：将 ArmModel 子类装饰后加入注册表。
    # 参数 key：大小写不敏感的机械臂标识（如 'franka' 或 'ur5'）。
    # 返回：把类加入 MANIP_REG 的装饰器。
    """Decorate an ArmModel subclass to add it to the registry.

    Args:
        key: The case-insensitive manipulator identifier (e.g., 'franka' or 'ur5').

    Returns:
        A decorator that adds the class to the MANIP_REG.
    """
    key = key.lower()  # 将注册键统一转为小写以便大小写不敏感查找

    def _decorator(cls: T) -> T:  # 内层装饰器，接收被装饰的类
        MANIP_REG[key] = cls  # 将该类按注册键存入机械臂注册表
        cls._registry_name = key  # 在类上记录注册名，供后续按名查找使用
        return cls  # 原样返回该类

    return _decorator  # 返回内层装饰器


def register_gripper(key: str) -> Callable[[T], T]:  # 夹爪注册装饰器工厂，接收注册键返回装饰器
    # 说明：将 GripperModel 子类装饰后加入注册表。
    # 参数 key：大小写不敏感的夹爪标识（如 'allegro' 或 'robotiq85'）。
    # 返回：把类加入 GRIP_REG 的装饰器。
    """Decorate a GripperModel subclass to add it to the registry.

    Args:
        key: The case-insensitive gripper identifier (e.g., 'allegro' or 'robotiq85').

    Returns:
        A decorator that adds the class to the GRIP_REG.
    """
    key = key.lower()  # 将注册键统一转为小写以便大小写不敏感查找

    def _decorator(cls: T) -> T:  # 内层装饰器，接收被装饰的类
        GRIP_REG[key] = cls  # 将该类按注册键存入夹爪注册表
        cls._registry_name = key  # 在类上记录注册名，供后续按名查找使用
        return cls  # 原样返回该类

    return _decorator  # 返回内层装饰器
