"""Keyboard device helper for real-time action input.

This version:
- Works on Linux/Windows/macOS with pynput.
- Avoids AttributeError on release by safely extracting chars.
- Normalizes chars to lowercase.
- Provides QWERTY and AZERTY mapping presets.
"""
# 中文释义：用于实时动作输入的键盘设备辅助类。本版本基于 pynput 跨平台工作，
# 安全提取字符以避免释放时的 AttributeError，将字符统一转小写，并提供 QWERTY 与 AZERTY 两种键位预设。

from pynput.keyboard import Key, KeyCode, Listener  # pynput 键盘模块：Key（特殊键）、KeyCode（普通键）、Listener（监听器）

from dexsuite.devices.device import Device  # 导入设备基类

MAPPING_AZERTY = {  # AZERTY 键盘布局的按键映射预设
    "pos": [("z", "s"), ("q", "d"), ("e", "a")],  # 平移三轴：z/s、q/d、e/a 分别控制正负方向
    "rot": [("h", "k"), ("j", "u"), ("y", "i")],  # 旋转三轴：h/k、j/u、y/i 分别控制正负方向
    "gripper": [("p", "o")],  # 夹爪：p/o 控制开合
    "reset": [("r", "r")],  # 复位：r 键触发
}

MAPPING_QWERTY = {  # QWERTY 键盘布局的按键映射预设
    "pos": [(Key.up, Key.down), (Key.left, Key.right), ("u", "j")],  # 平移：上下左右方向键 + u/j
    "rot": [("b", "m"), ("n", "h"), ("g", "v")],  # 旋转：b/m、n/h、g/v
    "gripper": [("p", "o")],  # 夹爪：p/o
    "reset": [("r", "r")],  # 复位：r
}

DEFAULT_MAPPING = MAPPING_QWERTY  # keep your default; pass MAPPING_AZERTY to switch：默认使用 QWERTY 映射，可传 AZERTY 切换


class Keyboard(Device):
    """Listen to keyboard input and produce action dictionaries."""
    # 中文释义：监听键盘输入并生成动作字典。

    def __init__(
        self,
        controller: str,
        normalized: bool,
        pos_sens: float = 1.0,
        rot_sens: float = 1.0,
        mapping: dict = DEFAULT_MAPPING,
        gripper: bool = False,
    ):
        # 初始化键盘设备：控制器名称、归一化标志、平动/转动灵敏度、键位映射、是否启用夹爪
        super().__init__(controller, normalized, gripper)  # 调用基类初始化
        if self.controller != "OSCPose":  # 键盘只支持 OSCPose 控制器
            raise ValueError("Wrong controller entered. Keyboard only accepts OSCPose")  # 否则报错

        self.mapping = dict(mapping)  # copy to be safe：复制键位映射，避免外部修改影响
        self.action = {"pose": [0, 0, 0, 0, 0, 0], "event": None, "meta": {}}  # 初始化动作字典（6 维 pose）
        if gripper:  # 若启用夹爪
            self.action["gripper"] = [0]  # 添加夹爪动作初值
        if mapping.get("reset") is not None:  # 若映射含复位键
            self.action["reset"] = [0]  # 添加复位动作初值

        # sensitivities 灵敏度处理
        if normalized:  # 归一化模式下
            self.pos_sens = min(pos_sens, 1.0)  # 平动灵敏度限制到不超过 1
            self.rot_sens = min(rot_sens, 1.0)  # 转动灵敏度限制到不超过 1
        else:  # 非归一化模式
            self.pos_sens = pos_sens  # 直接使用给定平动灵敏度
            self.rot_sens = rot_sens  # 直接使用给定转动灵敏度

        # listener 键盘监听器
        self.listener = Listener(on_press=self.on_press, on_release=self.on_release)  # 创建监听器并绑定按下/释放回调
        self.listener.start()  # 启动监听器（后台线程）

    @staticmethod
    def _get_char(key):
        """Return the lowercase character for Key/KeyCode or None for special keys."""
        # 中文释义：对 Key/KeyCode 返回小写字符；无法识别的键返回 None。
        if isinstance(key, KeyCode) and key.char:  # 普通按键且有字符时
            return key.char.lower()  # 返回小写字符
        elif isinstance(key, Key):  # handle special keys like arrows：处理方向键等特殊键
            return key  # 直接返回特殊键对象
        return None  # 其他情况返回 None

    def on_press(self, key):
        # 按下回调：根据按键更新动作字典
        char = self._get_char(key)  # 提取按键对应字符
        if not char:  # 无字符则忽略
            return
        self.action["event"] = str(char)  # 记录当前按键事件

        for name, mapping in self.mapping.items():  # 遍历映射的各分量
            sens = 1.0  # 默认灵敏度为 1
            offset = 0  # 默认在 pose 数组中的偏移为 0
            if name == "pos":  # 平移分量
                sens = self.pos_sens  # 使用平动灵敏度
                name = "pose"  # map to action key：映射到动作键 pose
            elif name == "rot":  # 旋转分量
                sens = self.rot_sens  # 使用转动灵敏度
                name = "pose"  # 映射到动作键 pose
                offset = 3  # 旋转从 pose 数组下标 3 开始

            for i, keys in enumerate(mapping):  # 遍历该分量的每个轴
                if char == keys[0]:  # 按下正方向键
                    self.action[name][i + offset] = sens  # 设该轴为 +sens
                elif char == keys[1]:  # 按下负方向键
                    self.action[name][i + offset] = -sens  # 设该轴为 -sens

    def on_release(self, key):
        # 释放回调：松开按键时将对应分量归零
        char = self._get_char(key)  # 提取释放按键对应字符
        if char is None:  # 无法识别则忽略
            return
        self.action["event"] = None  # 清空按键事件

        for name, mapping in self.mapping.items():  # 遍历映射各分量
            offset = 0  # 默认偏移为 0
            if name == "gripper":  # 夹爪分量
                for i, keys in enumerate(mapping):  # 遍历夹爪各键
                    if char in keys:  # 若松开夹爪键
                        self.action[name][i] = 0  # 夹爪归零
                continue  # 夹爪处理完毕，继续下一个分量
            if name == "rot":  # 旋转分量
                name = "pose"  # 映射到 pose
                offset = 3  # 旋转从下标 3 开始
            elif name == "pos":  # 平移分量
                name = "pose"  # 映射到 pose

            for i, keys in enumerate(mapping):  # 遍历该分量每个轴
                if char in keys:  # 若松开该轴键
                    self.action[name][i + offset] = 0  # 该轴归零
