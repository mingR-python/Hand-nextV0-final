"""Action-change gate for interactive data collection scripts."""  # 模块文档字符串：交互式数据采集脚本的动作变化门控器

import numpy as np  # 导入 NumPy：用于数组计算


class AutoPauser:  # 定义动作自动暂停器类：重复动作超过阈值才放行
    """Gate repeated actions until they move beyond a configured threshold."""  # 类文档字符串：门控重复动作，直到其移动超过设定阈值

    def __init__(  # 构造函数：初始化暂停器状态
        self,  # 实例自身引用
        action_space: int = 0,  # 动作空间维度数，默认 0
        trigger_range: list[float] | None = None,  # 每个动作维度的触发阈值列表，默认 None
        initial_action=None,  # 初始动作值，默认 None
    ):
        """Initialize the pauser state and per-dimension movement thresholds."""  # 方法文档字符串：初始化暂停器状态与各维度移动阈值
        self.action_space = action_space  # 保存动作空间维度数
        if trigger_range is None:  # 若未提供触发阈值
            trigger_range = [0.0] * action_space  # 则用 0.0 填充每个维度作为默认阈值
        self.trigger_range = np.asarray(trigger_range, dtype=np.float32)  # 将阈值转为 float32 的 NumPy 数组并保存
        if self.trigger_range.size != self.action_space:  # 若阈值数组长度与动作维度数不一致
            raise ValueError("trigger_range does not match action space")  # 抛出异常：阈值与动作空间不匹配
        if initial_action is None or len(initial_action) == self.action_space:  # 若初始动作为空或长度与动作维度一致
            self.action = initial_action  # 则保存该初始动作
        else:  # 否则（长度不匹配）
            raise ValueError("new action does not match action space")  # 抛出异常：动作与动作空间不匹配

    def set_action(self, new_action):  # 定义无条件更新当前动作的方法
        """Update the action unconditionally, without checking the trigger range."""  # 方法文档字符串：无条件更新动作，不检查触发阈值
        if new_action is None or len(new_action) == self.action_space:  # 若新动作为空或长度匹配
            self.action = new_action  # 则保存新动作
        else:  # 否则（长度不匹配）
            raise ValueError("new action does not match action space")  # 抛出异常：动作与动作空间不匹配

    def check_movement(self, new_action):  # 定义检查动作移动是否超过触发阈值的方法
        """Check whether the action moved beyond the trigger.

        If so, update the stored action and return True.
        """  # 方法文档字符串：检查动作是否移动超过阈值；若超过则更新存储的动作并返回 True
        if len(new_action) != self.action_space:  # 若新动作长度与动作维度数不一致
            raise ValueError("new action does not match action space")  # 抛出异常：动作与动作空间不匹配

        if self.action is None:  # 若尚未存储任何动作（首次调用）
            self.action = new_action  # 直接保存新动作
            return True  # 返回 True 表示已记录该动作

        diff = np.abs(  # 计算每个维度上当前动作与新动作的绝对差值
            [self.action[i] - new_action[i] for i in range(self.action_space)],  # 逐维度求差
        )
        trigger = diff > self.trigger_range  # 生成布尔数组：哪些维度的差值超过阈值
        if np.any(trigger):  # 若任一维度超过阈值
            self.action = new_action  # 更新存储的动作
            return True  # 返回 True 表示检测到有效移动
        return False  # 否则返回 False 表示移动未超过阈值
