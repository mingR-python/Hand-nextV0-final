"""Safe with a lever handle, door and dial (Artiverse safe/objaverse_xl/0e5a638...) -> task/safe.

Body 35.4 x 45.7 x 60 cm, front = -y, door hinge at +x (axis +z, opens toward -y). Collision: hollow
box primitives for the body (cavity x +-0.146, y [-0.207, 0.165], z [-0.181, 0.279]), box shelves,
box door slab, cylinder dial, CoACD pieces for the three-spoke handle (the only non-convex part).
The source materials are flat grey; the body/door are recoloured steel blue, the handle brass, the dial silver.
"""  # 模块文档字符串：带杠杆把手、门和转盘的保险箱，由 Artiverse 模型转换为 task/safe 资产

import math  # 导入 math：计算 pi 常量以设置圆柱朝向

from _common import Box, Cylinder, JointSpec, LinkSpec, OBJECTS_ROOT, attribution_text, find_model_urdf, import_model  # 导入公共工具：盒体/圆柱/关节/连杆规格、资源根目录、来源声明、URDF 查找与模型导入

CAT, SRC, MID = "safe", "objaverse_xl", "0e5a6386402c13fddcca2730fab2859c35cface4794b6cee0046eebc1e3ae38d"  # Artiverse 类别、来源子集与模型 ID

XO, YF, YB, ZO = 0.1769, -0.2071, 0.2501, 0.30  # outer half-x, front y, back y, half-z（外半宽、前壁 y、后壁 y、外半高，米）
XI, YI, ZT, ZB = 0.146, 0.165, 0.279, -0.181  # cavity half-x, cavity back y, cavity top z, cavity floor z（内腔半宽、内腔后壁 y、内腔顶 z、内腔底 z，米）
DOOR_ORIGIN = (0.14182338, -0.20319238, 0.04162523)  # 门铰链在连杆坐标系中的原点（米）
DIAL_ORIGIN = (0.14182338 - 0.13768907, -0.20319238 - 0.00457467, 0.04162523 - 0.13159613)  # 转盘在连杆坐标系中的原点（米）

BASE_BOXES = [  # 箱体碰撞体：由后壁、两侧门框、顶板与底板围成中空盒体
    Box.from_bounds((-XO, YI, -ZO), (XO, YB, ZO)),  # back wall（后壁）
    Box.from_bounds((-XO, YF, -ZO), (-XI, YI, ZO)),  # -x jamb（-x 侧门框）
    Box.from_bounds((XI, YF, -ZO), (XO, YI, ZO)),  # +x jamb（+x 侧门框）
    Box.from_bounds((-XI, YF, ZT), (XI, YI, ZO)),  # top（顶板）
    Box.from_bounds((-XI, YF, -ZO), (XI, YI, ZB)),  # bottom / plinth（底板/底座）
]  # BASE_BOXES 列表结束
SHELF_TOP = Box.from_bounds((-0.1667, -0.1492, 0.0949), (0.1667, 0.2315, 0.1025))  # 上层隔板盒体
SHELF_BOT = Box.from_bounds((-0.1667, -0.1492, -0.0318), (0.1667, 0.2315, -0.0201))  # 下层隔板盒体


def _door_box() -> Box:  # 构造门板碰撞盒（相对门铰链原点平移）
    lo = (-0.1302 - DOOR_ORIGIN[0], -0.195 - DOOR_ORIGIN[1], -0.1798 - DOOR_ORIGIN[2])  # 门板包围盒最小角（扣除铰链原点偏移）
    hi = (0.1605 - DOOR_ORIGIN[0], -0.154 - DOOR_ORIGIN[1], 0.2557 - DOOR_ORIGIN[2])  # 门板包围盒最大角（扣除铰链原点偏移）
    return Box.from_bounds(lo, hi)  # 由包围盒两角构造盒体


def _hub_cylinder() -> Cylinder:  # 构造把手底座圆柱碰撞体
    """Handle boss (2_door__lambert2SG): x [-0.0523, 0.0257], y [-0.2234, -0.1978], z [0.0818, 0.1598], axis y."""  # 文档字符串：把手底座（材质 2_door__lambert2SG）的包围范围与轴向
    cx, cy, cz = 0.5 * (-0.0523 + 0.0257), 0.5 * (-0.2234 - 0.1978), 0.5 * (0.0818 + 0.1598)  # 取各轴包围范围中点作为圆柱中心
    return Cylinder(  # 返回圆柱碰撞体，坐标相对门铰链原点
        center=(cx - DOOR_ORIGIN[0], cy - DOOR_ORIGIN[1], cz - DOOR_ORIGIN[2]),  # 中心（扣除铰链原点偏移）
        radius=0.5 * (0.0257 + 0.0523),  # 半径 = 半宽度（米）
        length=0.2234 - 0.1978,  # 长度 = y 方向厚度（米）
        rpy=(math.pi / 2, 0.0, 0.0),  # 绕 x 轴旋转 90°，使圆柱轴对准 y 方向
    )  # Cylinder 构造结束


def _dial_cylinder() -> Cylinder:  # 构造转盘圆柱碰撞体
    cx, cy, cz = 0.5 * (-0.0358 + 0.0437), 0.5 * (-0.2229 - 0.1919), 0.5 * (-0.1296 - 0.0501)  # 取各轴包围范围中点作为圆柱中心
    return Cylinder(  # 返回圆柱碰撞体，坐标相对转盘原点
        center=(cx - DIAL_ORIGIN[0], cy - DIAL_ORIGIN[1], cz - DIAL_ORIGIN[2]),  # 中心（扣除转盘原点偏移）
        radius=0.5 * (0.0437 + 0.0358),  # 半径 = 半宽度（米）
        length=0.2229 - 0.1919,  # 长度 = y 方向厚度（米）
        rpy=(math.pi / 2, 0.0, 0.0),  # cylinder axis -> link y (door normal)（圆柱轴转至连杆 y 方向，即门法向）
    )  # Cylinder 构造结束


def main() -> None:  # 主函数：生成保险箱资产文件
    import_model(  # 调用模型导入函数，写出 URDF、网格、碰撞体与来源声明
        find_model_urdf(CAT, SRC, MID),  # 在 Artiverse 数据集中查找源 URDF 路径
        OBJECTS_ROOT / "task" / "safe",  # 输出目录：objects/task/safe
        "safe",  # 输出资产名称
        links={  # 各连杆的物理与碰撞规格
            "link_1_base": LinkSpec(mass=60.0, collision="primitives", primitives=BASE_BOXES),  # 箱体：质量 60 kg，中空盒体基础碰撞
            "link_5_shelf": LinkSpec(mass=1.0, collision="primitives", primitives=[SHELF_TOP]),  # 上层隔板：质量 1 kg，盒体碰撞
            "link_6_shelf": LinkSpec(mass=1.0, collision="primitives", primitives=[SHELF_BOT]),  # 下层隔板：质量 1 kg，盒体碰撞
            "link_2_door": LinkSpec(mass=12.0, collision="primitives", primitives=[_door_box(), _hub_cylinder()]),  # 门：质量 12 kg，门板盒体 + 把手底座圆柱碰撞
            "link_3_handle": LinkSpec(mass=0.8, collision="coacd", coacd_threshold=0.03, coacd_max_hulls=10),  # 三辐把手：质量 0.8 kg，CoACD 分解阈值 0.03、最多 10 个凸包
            "link_4_dial_lock": LinkSpec(mass=0.15, collision="primitives", primitives=[_dial_cylinder()]),  # 密码转盘：质量 0.15 kg，圆柱碰撞
        },  # links 参数结束
        joints={  # 各关节规格
            "joint_2_to_1": JointSpec(effort=200.0, damping=5.0, friction=3.0),  # 门铰链：最大力矩 200 N·m，阻尼 5.0，摩擦 3.0
            "joint_3_to_2": JointSpec(effort=50.0, damping=0.2, friction=0.3),  # 把手旋转关节：最大力矩 50 N·m，阻尼 0.2，摩擦 0.3
            "joint_4_to_2": JointSpec(effort=5.0, damping=0.02, friction=0.02),  # 转盘关节：最大力矩 5 N·m，阻尼 0.02，摩擦 0.02
        },  # joints 参数结束
        attribution=attribution_text(CAT, SRC, MID, "make_safe.py"),  # 生成含来源、许可证与生成脚本的声明文本
        mtl_colors={"Safe": (0.30, 0.38, 0.48), "lambert2SG": (0.72, 0.74, 0.78)},  # 按材质名重着色：箱体/门为钢蓝，其余为浅灰
        mtl_colors_by_file={"3_handle": (0.82, 0.64, 0.24), "4_dial_lock": (0.86, 0.87, 0.90)},  # 按文件名前缀重着色：把手为黄铜色，转盘为银色
    )  # import_model 调用结束


if __name__ == "__main__":  # 作为脚本直接运行时
    main()  # 执行主函数
