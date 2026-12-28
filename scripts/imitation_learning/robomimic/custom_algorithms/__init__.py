"""Register DexSuite custom robomimic algorithms."""  # 模块文档字符串：注册 DexSuite 自定义的 robomimic 算法

from .registry import register_custom_algorithms  # 从本包 registry 模块导入自定义算法注册函数

__all__ = ["register_custom_algorithms"]  # 声明对外暴露的公开接口列表
