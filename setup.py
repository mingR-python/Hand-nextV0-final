"""Setuptools shim for tools that still call setup.py; the configuration lives in pyproject.toml."""  # 模块文档字符串：兼容仍调用 setup.py 的工具，真实构建配置位于 pyproject.toml

from setuptools import setup  # 导入 setuptools 的 setup 入口，仅作为兼容垫片

setup()  # 读取 pyproject.toml 中的构建配置并执行打包/安装（无显式参数）
