# 模块说明：仓库本地的 DexSuite 环境交互式构建器。
# 它负责拼装 `dexsuite.make` 配置，但不作为已安装的 `dexsuite` 运行时包的一部分；
# 运行器保持动作以 torch 原生张量形式传递，并仅在选中时才加载可选的遥操作设备。
"""Repo-local interactive builder for DexSuite environments.

The builder assembles `dexsuite.make` configurations without becoming part of
the installed `dexsuite` runtime package. The runner keeps actions torch-native
and loads optional teleoperation devices only when selected.
"""

from __future__ import annotations  # 启用延迟求值的类型注解（兼容旧版 Python）

__all__ = ["__version__"]  # 定义本模块对外公开的名称列表，仅导出 __version__

__version__ = "0.1.0"  # 定义包版本号（语义化版本 0.1.0）
