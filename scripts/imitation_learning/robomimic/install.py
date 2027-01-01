"""Install robomimic 0.5.0 for DexSuite imitation learning.

robomimic 0.5.0 is not on PyPI (PyPI has 0.3.0, which these recipes do not run on), and its own dependency pins
(huggingface_hub 0.23, transformers 4.41, diffusers 0.11) would downgrade what LeRobot and the diffusion policy need.
So it is installed from its v0.5.0 tag without its dependencies; the ones it really uses come with dexsuite's
"il" extra. From the repository root:

    pip install -e ".[il]"
    python -m scripts.imitation_learning.robomimic.install

Works in pip and uv environments. Run it again any time; it only reinstalls robomimic.
"""
# 模块文档字符串：为 DexSuite 模仿学习安装 robomimic 0.5.0。
# robomimic 0.5.0 不在 PyPI 上（PyPI 只有 0.3.0，这些脚本无法在其上运行），而它自身的依赖钉死版本
# （huggingface_hub 0.23、transformers 4.41、diffusers 0.11）会降级 LeRobot 和扩散策略所需的版本。
# 因此从其 v0.5.0 tag 安装且不带依赖；它真正用到的依赖随 dexsuite 的 "il" extra 一起提供。在仓库根目录执行：
#     pip install -e ".[il]"
#     python -m scripts.imitation_learning.robomimic.install
# 在 pip 与 uv 环境中均可工作。可随时重复运行；它只会重装 robomimic。

from __future__ import annotations  # 启用延迟注解求值

import importlib  # 导入 importlib，用于失效缓存
import importlib.metadata  # 导入包元数据，用于查询已安装版本
import importlib.util  # 导入模块查找工具，用于检测依赖是否存在
import shutil  # 导入 shutil，用于查找可执行文件（uv）
import subprocess  # 导入 subprocess，用于调用外部命令
import sys  # 导入 sys，用于访问当前解释器路径

ROBOMIMIC = "robomimic @ git+https://github.com/ARISE-Initiative/robomimic.git@v0.5.0"  # robomimic 的安装说明（指定 git tag v0.5.0）
VERSION = "0.5.0"  # 期望安装的 robomimic 版本号


def installed_version() -> str | None:  # 定义查询已安装 robomimic 版本的函数
    """The installed robomimic version, or None."""  # 文档字符串：返回已安装的 robomimic 版本，未安装则返回 None
    try:  # 尝试读取版本
        return importlib.metadata.version("robomimic")  # 返回 robomimic 包的版本号
    except importlib.metadata.PackageNotFoundError:  # 若包未安装
        return None  # 返回 None


def install_command() -> list[str]:  # 定义生成安装命令的函数，返回命令参数列表
    """The install command: pip in this interpreter if it has pip, else uv pointed at this interpreter."""  # 文档字符串：安装命令——若本解释器有 pip 则用 pip，否则用指向本解释器的 uv
    has_pip = (  # 通过运行 pip --version 判断是否有 pip
        subprocess.run(  # 运行子进程
            [sys.executable, "-m", "pip", "--version"], capture_output=True, check=False  # 用本解释器运行 pip --version，捕获输出且不因非零退出抛异常
        ).returncode  # 取返回码
        == 0  # 返回码 0 表示 pip 可用
    )  # 结束 has_pip 计算
    if has_pip:  # 若有 pip
        return [  # 返回 pip 安装命令列表
            sys.executable,  # 解释器可执行文件
            "-m",  # 以模块方式运行
            "pip",  # pip 模块
            "install",  # 安装动作
            "--no-deps",  # 不安装依赖
            "--force-reinstall",  # 强制重装
            ROBOMIMIC,  # 安装目标（robomimic v0.5.0）
        ]  # 结束命令列表
    uv = shutil.which("uv")  # 查找 uv 可执行文件路径
    if uv:  # 若找到 uv
        return [  # 返回 uv 安装命令列表
            uv,  # uv 可执行文件
            "pip",  # uv 的 pip 子命令
            "install",  # 安装动作
            "--python",  # 指定目标解释器
            sys.executable,  # 使用当前解释器
            "--no-deps",  # 不安装依赖
            "--reinstall",  # 重装
            ROBOMIMIC,  # 安装目标
        ]  # 结束命令列表
    raise SystemExit(  # 既无 pip 也无 uv，则退出并报错
        "Neither pip nor uv is available for this Python; install one of them first."  # 提示信息
    )  # 结束异常


def main() -> None:  # 定义主函数
    """Install robomimic 0.5.0 without its pins, then check it and the dependencies the recipes import."""  # 文档字符串：不带钉死依赖安装 robomimic 0.5.0，然后检查其版本与脚本导入的依赖
    cmd = install_command()  # 生成安装命令
    print("[install] " + " ".join(cmd), flush=True)  # 打印即将执行的命令并刷新输出
    subprocess.run(cmd, check=True)  # 执行安装命令，失败则抛异常  # noqa: S603 - a fixed command: this interpreter's pip or uv, and a pinned tag（固定命令：本解释器的 pip 或 uv，且为钉死的 tag）
    importlib.invalidate_caches()  # 失效导入缓存，使新安装的包立即可见
    version = installed_version()  # 查询安装后的版本
    if version != VERSION:  # 若版本与期望不一致
        raise SystemExit(f"[install] expected robomimic {VERSION}, found {version}")  # 报错退出
    needed = (  # 需要检查的依赖元组
        "h5py",  # HDF5 文件读写库
        "tensorboardX",  # TensorBoard 日志库
        "transformers",  # HuggingFace Transformer 库（ACT 骨干用）
        "diffusers",  # 扩散模型库（扩散策略用）
        "imageio",  # 图像读写库
        "matplotlib",  # 绘图库
        "termcolor",  # 终端彩色输出库
        "psutil",  # 进程与系统监控库
    )  # 结束元组
    missing = [module for module in needed if importlib.util.find_spec(module) is None]  # 筛出未安装的依赖模块
    if missing:  # 若有缺失依赖
        raise SystemExit(  # 报错退出
            f'[install] robomimic is in, but {", ".join(missing)} are missing: pip install -e ".[il]"'  # 提示缺失项与修复命令
        )  # 结束异常
    print(  # 打印安装完成信息
        f"[install] robomimic {version} ready for scripts/imitation_learning/robomimic/train.py",  # 提示已就绪及下一步脚本路径
        flush=True,  # 刷新输出
    )  # 结束调用


if __name__ == "__main__":  # 若作为主模块直接运行
    main()  # 执行主函数
