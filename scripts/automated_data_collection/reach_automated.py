"""Run automated data collection for the reach task."""  # 模块文档字符串：reach 任务采集入口
# 中文释义：运行 reach（触达）任务的自动化数据采集。

from __future__ import annotations  # 启用延迟注解求值

from collections.abc import Sequence  # 导入序列抽象基类用于类型标注

try:  # 优先以包内路径导入
    from scripts.automated_data_collection.planner import (  # 从包内规划器模块导入
        ObjectTarget,  # 导入物体目标类型
        Planner,  # 导入规划器基类
        Primitive,  # 导入运动原语类型
        tcp_pos,  # 导入 TCP 位置读取函数
    )  # 结束包内导入
    from scripts.automated_data_collection.utils.cli import run_planner_script  # 导入通用脚本运行函数
except ModuleNotFoundError:  # pragma: no cover - direct file execution fallback.  # 直接运行本文件时的兜底导入
    from planner import (  # type: ignore[no-redef]
        ObjectTarget,  # 从本地目录导入物体目标类型
        Planner,  # 从本地目录导入规划器基类
        Primitive,  # 从本地目录导入运动原语类型
        tcp_pos,  # 从本地目录导入 TCP 位置读取函数
    )  # 结束本地导入
    from utils.cli import run_planner_script  # type: ignore[no-redef]  # 从本地目录导入通用脚本运行函数


class ReachPlanner(Planner):  # reach 任务规划器
    """Planner implementation for reach."""  # 文档字符串：reach 规划器实现
    # 中文释义：reach 任务的规划器实现。

    task = "reach"  # 任务名

    @property  # 只读属性装饰器
    def control_pos(self):  # 闭环控制位置
        """Use the TCP itself for reach success alignment."""  # 文档字符串：以 TCP 作为对齐基准
        # 中文释义：直接用 TCP 位置作为触达成功的对齐基准。
        return tcp_pos  # 返回观测到的 TCP 位置

    def tcp_target_for_control_target(self, _obs: dict, control_target):  # 控制目标即 TCP 目标
        """Reach targets already refer to the TCP."""  # 文档字符串：目标已指向 TCP
        # 中文释义：触达目标本身就指向 TCP，无需坐标变换。
        return control_target  # 原样返回控制目标

    def build_primitives(self, _obs: dict) -> Sequence[Primitive]:  # 构建 reach 原语序列
        """Return the reach primitive."""  # 文档字符串：返回 reach 原语
        # 中文释义：返回触达任务的单一运动原语。
        return [  # 返回原语列表
            Primitive(  # 构造一个运动原语
                "reach:target",  # 原语名称
                ObjectTarget("target_pos"),  # 目标为 target_pos 物体位置
                self.args.move_steps,  # 运动步数
                0.0,  # 起始夹爪开合值
                0.0,  # 结束夹爪开合值
                tolerance=self.args.motion_tolerance,  # 到达容差
            ),  # 结束原语构造
        ]  # 结束原语列表


def main() -> int:  # 采集入口函数
    """Run the reach collector."""  # 文档字符串：运行 reach 采集器
    # 中文释义：运行 reach 数据采集器。
    return run_planner_script(ReachPlanner)  # 委托通用脚本运行函数


if __name__ == "__main__":  # 作为脚本直接执行时
    raise SystemExit(main())  # 作为脚本直接执行时运行 main 并退出
