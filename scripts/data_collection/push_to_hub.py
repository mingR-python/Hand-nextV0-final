"""Push a local LeRobot dataset run folder to the Hugging Face Hub.

This script uploads a local LeRobot dataset run folder to the Hugging Face Hub.
The target repository name is derived from the run's metadata (meta/env_config.json).
An optional integer variation suffix can be appended for convenience.
"""  # 模块文档字符串：把本地 LeRobot 数据集运行目录上传到 Hugging Face Hub，目标仓库名由元数据推导

from __future__ import annotations  # 启用延迟注解求值（支持字符串形式的类型注解）

import argparse  # 导入命令行参数解析模块
import json  # 导入 JSON 解析模块：读取元数据配置文件
import os  # 导入 OS 模块：设置环境变量
import sys  # 导入 sys 模块：写入标准错误并退出
import tempfile  # 导入临时文件模块：设置临时目录
from collections.abc import Iterable  # 导入 Iterable 抽象基类：用于类型标注
from pathlib import Path  # 导入 Path：路径操作
from typing import Any  # 导入 Any：任意类型标注

from huggingface_hub.utils import HfHubHTTPError  # 导入 HF Hub 的 HTTP 异常：捕获上传失败


def _slug(s: Any | None) -> str | None:  # 定义把字符串规范化为仓库友好 slug 的函数
    """Normalize a string into a repo-friendly slug.

    Args:
        s: Input that should represent a string-like value.

    Returns:
        A lowercase, underscore-separated, safe string or None.
    """  # 函数文档字符串：把字符串规范化为仓库友好的 slug（小写、安全字符）
    if s is None:  # 若输入为 None
        return None  # 返回 None
    s = str(s).strip().lower().replace(" ", "_")  # 转字符串、去空白、转小写、空格替换为下划线
    s = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in s)  # 仅保留字母数字和 ._- 字符，其余替换为下划线
    s = s.strip("_-")  # 去除首尾的下划线和横杠
    return s or None  # 若结果为空则返回 None，否则返回结果


def derive_repo_id(  # 定义根据元数据推导仓库 ID 的函数
    run_path: Path,  # 数据集运行目录
    *,  # 后续参数仅能按关键字传入
    owner: str = "anashoussaini",  # HF Hub 命名空间/所有者
    variation: int | None = None,  # 可选整数变化后缀
) -> str:  # 返回完整仓库 ID
    """Derive a Hugging Face datasets repository ID from meta/env_config.json.

    Repo naming rules:
      - Single-arm: "{task}_{manipulator}" plus optional "_{gripper}".
      - Bimanual:
        - If left and right are identical: "{task}_{manipulator}" plus optional
          "_{gripper}".
        - Otherwise: "{task}_left_{l_manip}[_l_grip]_right_{r_manip}[_r_grip]".
      - If variation is provided, append "_{variation}".

    Args:
        run_path: Path to the dataset root (must contain meta/).
        owner: HF Hub namespace/owner (for example, "lerobot" or your username).
        variation: Optional integer appended to the repo name.

    Returns:
        Fully qualified repo ID "{owner}/{repo_name}".

    Raises:
        FileNotFoundError: If meta/env_config.json is missing.
        KeyError: If required fields are missing.
    """  # 函数文档字符串：从 meta/env_config.json 推导出 HF 数据集仓库 ID
    cfg_path = run_path / "meta" / "env_config.json"  # 构造元数据配置文件路径
    if not cfg_path.exists():  # 若配置文件不存在
        raise FileNotFoundError(f"env_config.json not found at: {cfg_path}")  # 抛出文件不存在异常

    with cfg_path.open("r") as f:  # 以读模式打开配置文件
        cfg = json.load(f)  # 解析 JSON 内容到字典

    task = _slug(cfg.get("task"))  # 读取并清洗任务名
    if not task:  # 若任务名为空
        raise KeyError("Missing 'task' at top-level of env_config.json")  # 抛出缺少字段异常

    options = cfg.get("options") or {}  # 读取 options 字段，缺省为空字典
    robot = options.get("robot") or {}  # 读取 robot 字段，缺省为空字典
    robot_type = robot.get("type_of_robot")  # 读取机器人类型字段

    if robot_type == "single":  # 若为单臂机器人
        single = robot.get("single") or {}  # 读取 single 字段，缺省为空字典
        manip = _slug(single.get("manipulator"))  # 读取并清洗机械臂名
        grip = _slug(single.get("gripper"))  # 读取并清洗手爪名
        if not manip:  # 若机械臂名为空
            raise KeyError("single.manipulator missing in env_config.json")  # 抛出缺少字段异常
        repo_name = f"{task}_{manip}" + (f"_{grip}" if grip else "")  # 拼接仓库名（可选手爪后缀）
    else:  # 否则（双臂机器人）
        left = robot.get("left") or {}  # 读取左臂字段
        right = robot.get("right") or {}  # 读取右臂字段
        l_manip, l_grip = _slug(left.get("manipulator")), _slug(left.get("gripper"))  # 清洗左右机械臂与手爪名
        r_manip, r_grip = _slug(right.get("manipulator")), _slug(right.get("gripper"))  # 清洗右臂机械臂与手爪名
        if not l_manip or not r_manip:  # 若左右机械臂名缺失
            raise KeyError(  # 抛出缺少字段异常
                "bimanual requires left.manipulator and right.manipulator in env_config.json",  # 异常信息
            )
        if l_manip == r_manip and l_grip == r_grip:  # 若左右完全相同
            repo_name = f"{task}_{l_manip}" + (f"_{l_grip}" if l_grip else "")  # 使用对称命名
        else:  # 否则（左右不同）
            left_part = f"left_{l_manip}" + (f"_{l_grip}" if l_grip else "")  # 构造左侧命名部分
            right_part = f"right_{r_manip}" + (f"_{r_grip}" if r_grip else "")  # 构造右侧命名部分
            repo_name = f"{task}_{left_part}_{right_part}"  # 拼接非对称仓库名

    if variation is not None:  # 若提供了变化后缀
        repo_name = f"{repo_name}_{int(variation)}"  # 追加整数变化后缀

    return f"{owner}/{repo_name}"  # 返回完整仓库 ID


def push_folder_to_hub(  # 定义把目录推送到 HF Hub 的函数
    run_dir: Path,  # 本地数据集目录
    repo_id: str,  # 目标 owner/repo
    *,  # 后续参数仅能按关键字传入
    branch: str | None = None,  # 可选分支名
    private: bool = False,  # 是否私有
    push_videos: bool = True,  # 是否上传视频
    allow_patterns: Iterable[str] | str | None = None,  # 上传过滤模式
    upload_large_folder: bool = False,  # 是否使用大文件夹上传 API
    **card_kwargs: Any,  # 额外的数据集卡片字段
) -> None:  # 无返回值
    """Push the given run folder to the HF Hub as a datasets repository.

    Args:
        run_dir: Local dataset directory.
        repo_id: Target "owner/repo" on the Hub.
        branch: Optional branch name.
        private: Whether to create/update as private.
        push_videos: Include the videos/ folder in the upload.
        allow_patterns: Optional upload filters (glob or list of globs).
        upload_large_folder: Use the large-folder API (more robust).
        card_kwargs: Extra dataset card fields (for example, pretty_name).
    """  # 函数文档字符串：把运行目录作为数据集仓库推送到 HF Hub
    from lerobot.datasets.lerobot_dataset import LeRobotDataset  # 延迟导入 LeRobotDataset 类（避免顶层依赖）

    ds = LeRobotDataset(repo_id=repo_id, root=str(run_dir))  # 用仓库 ID 和本地目录构造数据集对象
    ds.push_to_hub(  # 调用推送方法上传
        branch=branch,  # 分支
        private=private,  # 是否私有
        push_videos=push_videos,  # 是否上传视频
        allow_patterns=allow_patterns,  # 过滤模式
        upload_large_folder=upload_large_folder,  # 大文件夹模式
        **card_kwargs,  # 展开额外卡片字段
    )


def parse_args() -> argparse.Namespace:  # 定义解析命令行参数的函数
    """Parse command-line arguments."""  # 函数文档字符串：解析命令行参数
    p = argparse.ArgumentParser(  # 创建参数解析器
        description="Push a local LeRobot dataset run folder to the Hugging Face Hub.",  # 程序描述
    )
    p.add_argument(  # 添加 --path 参数
        "--path",  # 参数名
        required=True,  # 必填
        help="Path to the run folder (must contain data/, meta/ ...).",  # 帮助信息
    )
    p.add_argument(  # 添加 --owner 参数
        "--owner",  # 参数名
        default="anashoussaini",  # 默认所有者
        help='Hub owner/namespace, e.g. "lerobot" or your username.',  # 帮助信息
    )
    p.add_argument(  # 添加 --repo-id 参数
        "--repo-id",  # 参数名
        default=None,  # 默认 None
        help='Exact Hub dataset repo ID, e.g. "my-org/lift_auto".',  # 帮助信息
    )
    p.add_argument(  # 添加 --variation 参数（及别名 --var）
        "--variation",  # 参数名
        "--var",  # 参数别名
        type=int,  # 整数类型
        default=None,  # 默认 None
        help="Optional integer suffix appended to the repo name (e.g., _3).",  # 帮助信息
    )
    p.add_argument(  # 添加 --branch 参数
        "--branch",  # 参数名
        default=None,  # 默认 None
        help="Optional branch name to push to (created if missing).",  # 帮助信息
    )
    p.add_argument(  # 添加 --private 参数
        "--private",  # 参数名
        action="store_true",  # 存在即置 True
        help="Create/update the dataset repository as private.",  # 帮助信息
    )
    push_videos = p.add_mutually_exclusive_group()  # 创建互斥参数组（视频上传与否二选一）
    push_videos.add_argument(  # 在互斥组中添加 --push-videos
        "--push-videos",  # 参数名
        dest="push_videos",  # 目标属性名
        action="store_true",  # 存在即置 True
        default=True,  # 默认 True
        help="Include videos/ in the upload (default).",  # 帮助信息
    )
    push_videos.add_argument(  # 在互斥组中添加 --no-push-videos
        "--no-push-videos",  # 参数名
        dest="push_videos",  # 目标属性名
        action="store_false",  # 存在即置 False
        help="Skip uploading videos/ (faster; only metadata + parquet).",  # 帮助信息
    )
    p.add_argument(  # 添加 --upload-large-folder 参数
        "--upload-large-folder",  # 参数名
        action="store_true",  # 存在即置 True
        help="Use large-folder upload API (slower, more robust).",  # 帮助信息
    )
    p.add_argument(  # 添加 --pretty-name 参数
        "--pretty-name",  # 参数名
        default=None,  # 默认 None
        help="Optional dataset card pretty_name.",  # 帮助信息
    )
    p.add_argument(  # 添加 --cache-dir 参数
        "--cache-dir",  # 参数名
        default=None,  # 默认 None
        help="Directory for temporary Hugging Face dataset caches.",  # 帮助信息
    )
    p.add_argument(  # 添加 --tmp-dir 参数
        "--tmp-dir",  # 参数名
        default=None,  # 默认 None
        help="Directory for Python temporary files during upload.",  # 帮助信息
    )
    return p.parse_args()  # 返回解析后的参数


def main() -> None:  # 定义脚本主入口函数
    """Main entry point for the script.

    Parses arguments, derives the repository ID, and calls the function
    to upload the dataset, handling any potential errors.
    """  # 函数文档字符串：主入口，解析参数、推导仓库 ID 并上传，同时处理潜在错误
    args = parse_args()  # 解析命令行参数
    run_dir = Path(args.path).resolve()  # 解析并归一化运行目录路径

    if not run_dir.exists():  # 若目录不存在
        print(f"[ERROR] Path does not exist: {run_dir}", file=sys.stderr)  # 向标准错误打印错误
        sys.exit(1)  # 以错误码 1 退出

    try:  # 尝试执行上传流程
        _configure_scratch_dirs(cache_dir=args.cache_dir, tmp_dir=args.tmp_dir)  # 配置缓存与临时目录
        repo_id = args.repo_id or derive_repo_id(  # 使用指定仓库 ID，否则推导
            run_dir,  # 运行目录
            owner=args.owner,  # 所有者
            variation=args.variation,  # 变化后缀
        )
        _validate_repo_id(repo_id)  # 校验仓库 ID
        print(f"[INFO] Repo ID: {repo_id}")  # 打印仓库 ID
        print(f"[INFO] Local path: {run_dir}")  # 打印本地路径

        card_kwargs = {}  # 初始化数据集卡片字段字典
        if args.pretty_name:  # 若提供了 pretty_name
            card_kwargs["pretty_name"] = args.pretty_name  # 写入卡片字段

        push_folder_to_hub(  # 调用上传函数
            run_dir,  # 本地目录
            repo_id,  # 仓库 ID
            branch=args.branch,  # 分支
            private=args.private,  # 是否私有
            push_videos=args.push_videos,  # 是否上传视频
            upload_large_folder=args.upload_large_folder,  # 大文件夹模式
            **card_kwargs,  # 展开卡片字段
        )
        print(f"[OK] Uploaded to https://huggingface.co/datasets/{repo_id}")  # 打印上传成功信息

    except (FileNotFoundError, KeyError) as e:  # 捕获推导仓库 ID 相关异常
        print(f"[ERROR] Failed to derive repo_id: {e}", file=sys.stderr)  # 打印错误
        sys.exit(1)  # 以错误码 1 退出
    except (HfHubHTTPError, OSError, RuntimeError, ValueError) as e:  # 捕获上传失败相关异常
        print(f"[ERROR] Upload failed: {e}", file=sys.stderr)  # 打印错误
        sys.exit(1)  # 以错误码 1 退出


def _configure_scratch_dirs(cache_dir: str | None, tmp_dir: str | None) -> None:  # 定义配置缓存与临时目录的函数
    if cache_dir is not None:  # 若提供了缓存目录
        cache_root = Path(cache_dir).expanduser().resolve()  # 展开用户路径并归一化
        cache_root.mkdir(parents=True, exist_ok=True)  # 递归创建目录
        os.environ["HF_DATASETS_CACHE"] = str(cache_root / "datasets")  # 设置 HF 数据集缓存路径
        os.environ["HF_HOME"] = str(cache_root / "home")  # 设置 HF 主目录
        os.environ["HF_HUB_CACHE"] = str(cache_root / "hub")  # 设置 HF Hub 缓存路径
    if tmp_dir is not None:  # 若提供了临时目录
        tmp_root = Path(tmp_dir).expanduser().resolve()  # 展开用户路径并归一化
        tmp_root.mkdir(parents=True, exist_ok=True)  # 递归创建目录
        os.environ["TMPDIR"] = str(tmp_root)  # 设置系统临时目录环境变量
        tempfile.tempdir = str(tmp_root)  # 设置 Python 临时目录


def _validate_repo_id(repo_id: str) -> None:  # 定义校验仓库 ID 的函数
    if "your_hf_username_or_org" in repo_id:  # 若仓库 ID 中仍包含占位符
        raise ValueError(  # 抛出异常提示替换占位符
            "Replace the placeholder repo id with your real Hugging Face owner, "
            'for example "--repo-id anashoussaini/lift_auto".',
        )
    if "/" not in repo_id:  # 若仓库 ID 不包含所有者前缀
        raise ValueError(  # 抛出异常提示必须包含所有者
            'Repo id must include an owner, for example "anashoussaini/lift_auto".',
        )


if __name__ == "__main__":  # 若作为主程序运行
    main()  # 调用主函数
