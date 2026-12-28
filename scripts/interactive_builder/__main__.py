"""Module entry point: python -m scripts.interactive_builder."""  # 模块文档字符串：本模块入口点，支持 `python -m scripts.interactive_builder` 启动

from __future__ import annotations  # 启用延迟求值的类型注解

if __package__:  # 如果以包形式（`python -m`）运行，__package__ 非空
    from scripts.interactive_builder.cli import main  # 从包的绝对路径导入 main 函数
else:  # 否则以脚本文件直接运行时 __package__ 为空
    from cli import main  # 从同目录的 cli 模块相对导入 main 函数

if __name__ == "__main__":  # 仅在作为主程序执行时进入（而非被 import）
    raise SystemExit(main())  # 执行 CLI 主函数，并将其返回值作为进程退出码
