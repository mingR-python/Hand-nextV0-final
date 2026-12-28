"""Shared bootstrap for the asset generators (``python scripts/assets/make_<asset>.py``)."""  # 模块文档字符串：资源生成脚本的公共引导模块

from __future__ import annotations  # 启用延迟注解求值

import sys  # 导入 sys 模块：操作模块搜索路径
from pathlib import Path  # 导入 Path：路径操作

REPO = Path(__file__).resolve().parents[2]  # 计算仓库根目录（本文件向上三级）
if str(REPO) not in sys.path:  # 若仓库根目录不在模块搜索路径中
    sys.path.insert(0, str(REPO))  # 将其插入搜索路径首位，使脚本可直接运行

from scripts.assets.artiverse_import import (  # noqa: E402  # 从资源导入模块导入公共工具（E402 允许导入位置靠后）
    OBJECTS_ROOT,  # 对象资源根目录常量
    Box,  # 盒体碰撞体数据类
    Cylinder,  # 圆柱碰撞体数据类
    JointSpec,  # 关节规格数据类
    LinkSpec,  # 连杆规格数据类
    attribution_text,  # 生成来源声明文本的函数
    find_model_urdf,  # 查找模型 URDF 的函数
    import_model,  # 导入并重写模型的函数
)

__all__ = ["OBJECTS_ROOT", "Box", "Cylinder", "JointSpec", "LinkSpec", "attribution_text", "find_model_urdf", "import_model"]  # 声明模块对外公开的名称
