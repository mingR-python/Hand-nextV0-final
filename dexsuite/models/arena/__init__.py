"""Expose arena model builders.

Submodules:
    arena: Arena configuration parsing and scene construction.
"""
# 模块文档字符串：暴露场景（arena）模型构建器；arena 子模块负责解析配置并搭建场景。

from .arena import Arena  # 从本包导入 Arena 场景构建器类

__all__ = ["Arena"]  # 公共导出名，仅暴露 Arena
