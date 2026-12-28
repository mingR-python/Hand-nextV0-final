"""Import every concrete environment module in this package.

Purpose
-------
Running this file has a single goal: make sure that each environment
module executes its own register_env decorator so that the
dexsuite.core.registry.ENV_REG table is populated.

Rules applied by the loader
---------------------------
- Only Python files that live directly in dexsuite/environments are
  considered.
- A module is skipped when its filename starts with an underscore.  This
  avoids importing helpers such as _utils.py.
- No symbols from the sub-modules are re-exported. Importing the module
  is done solely for the registration side effect.
"""
# 模块文档字符串：导入本包下所有具体环境模块，唯一目的是触发各自的 register_env 装饰器，填充 ENV_REG 注册表

from __future__ import annotations  # 启用延迟注解求值（PEP 563）

import importlib  # 提供 import_module 用于按名字动态导入模块
import pkgutil  # 提供 walk_packages 用于递归遍历包树

# --------------------------------------------------------------------- #
# 递归遍历包树
# --------------------------------------------------------------------- #
for spec in pkgutil.walk_packages(__path__, prefix=f"{__name__}."):  # 遍历本包及其子包下的所有模块
    leaf = spec.name.rsplit(".", 1)[-1]  # 取模块名最后一段（去掉包前缀）
    if leaf.startswith("_"):  # 若文件名以下划线开头（如 _utils.py 辅助模块）
        continue  # 跳过辅助模块
    importlib.import_module(spec.name)  # 导入该模块以触发其注册副作用
