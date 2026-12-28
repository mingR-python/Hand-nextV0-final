"""Double-hung window (Artiverse window/3dw/123e1b3...) -> task/window.

Frame 84.4 x 5.9 x 120 cm, front = -y. Lower sash ``link_2_panel`` slides on ``joint_2_to_4`` (+z,
0 = closed, 0.5356 = fully raised); the upper sash is frozen shut; the latch ``link_1_handle`` turns
about +z on the lower sash. Collision is box primitives (frame jambs/rails, sash slabs). The lower sash
gets an added lift rail (visual + collision box) on the front of its bottom rail: the Artiverse sash is a
flush slab with nothing to push down on.
"""  # 模块文档字符串：双悬式窗户，由 Artiverse 模型转换为 task/window 资产

from _common import Box, JointSpec, LinkSpec, OBJECTS_ROOT, attribution_text, find_model_urdf, import_model  # 导入公共工具：盒体/关节/连杆规格、资源根目录、来源声明、URDF 查找与模型导入

CAT, SRC, MID = "window", "3dw", "123e1b3f635350647c9627f5c2a486"  # Artiverse 类别、来源子集与模型 ID

XO, XI, Y, ZO, ZI = 0.4222, 0.3722, 0.0294, 0.6, 0.5581  # 外框半宽、内框半宽、半深、外半高、内半高（米）

FRAME_BOXES = [  # 窗框碰撞体：左右立柱与上下横梁
    Box.from_bounds((-XO, -Y, -ZO), (-XI, Y, ZO)),  # -x jamb（-x 侧立柱）
    Box.from_bounds((XI, -Y, -ZO), (XO, Y, ZO)),  # +x jamb（+x 侧立柱）
    Box.from_bounds((-XI, -Y, -ZO), (XI, Y, -ZI)),  # bottom rail（下横梁）
    Box.from_bounds((-XI, -Y, ZI), (XI, Y, ZO)),  # top rail（上横梁）
]  # FRAME_BOXES 列表结束
LOWER_SASH = [  # 下窗扇碰撞体：窗扇板与锁扣底座
    Box.from_bounds((-0.3785, -0.0216, -0.5559), (0.3785, 0.0002, 0.0328)),  # 下窗扇板体
    Box.from_bounds((-0.0113, -0.0217, 0.0315), (0.0414, -0.0011, 0.0487)),  # latch base（锁扣底座）
]  # LOWER_SASH 列表结束
LIFT_RAIL = Box(center=(0.0, -0.0216 - 0.015, -0.525), size=(0.30, 0.03, 0.02))  # top face z -0.515, 3 cm proud（附加提拉横条：前面外凸 3 cm，顶面 z=-0.515）
UPPER_SASH = [Box.from_bounds((-0.3785, 0.0002, -0.0052), (0.3785, 0.022, 0.5689))]  # 上窗扇板体（固定不动）


def main() -> None:  # 主函数：生成窗户资产文件
    import_model(  # 调用模型导入函数，写出 URDF、网格、碰撞体与来源声明
        find_model_urdf(CAT, SRC, MID),  # 在 Artiverse 数据集中查找源 URDF 路径
        OBJECTS_ROOT / "task" / "window",  # 输出目录：objects/task/window
        "window",  # 输出资产名称
        links={  # 各连杆的物理与碰撞规格
            "link_4_base": LinkSpec(mass=25.0, collision="primitives", primitives=FRAME_BOXES),  # 窗框：质量 25 kg，四根横梁/立柱盒体碰撞
            "link_2_panel": LinkSpec(  # 下窗扇：质量 2 kg，板体碰撞，另加可视提拉横条
                mass=2.0, collision="primitives", primitives=LOWER_SASH,  # 质量 2 kg，基础几何体碰撞
                visual_primitives=[LIFT_RAIL], visual_rgba=(0.45, 0.33, 0.20, 1.0),  # 附加可视提拉横条与棕色 RGBA
            ),  # link_2_panel 规格结束
            "link_3_panel": LinkSpec(mass=2.0, collision="primitives", primitives=UPPER_SASH),  # 上窗扇：质量 2 kg，板体碰撞（固定）
            "link_1_handle": LinkSpec(mass=0.05, collision="hull"),  # 锁扣：质量 0.05 kg，单个视觉凸包碰撞
        },  # links 参数结束
        joints={  # 各关节规格
            "joint_2_to_4": JointSpec(lower=0.0, upper=0.5356, effort=200.0, damping=20.0, friction=30.0),  # 下窗扇移动关节：行程 0~0.5356 m（0 关闭，0.5356 完全升起），最大力 200 N
            "joint_3_to_4": JointSpec(type="fixed"),  # 上窗扇与窗框固定（冻结）
            "joint_1_to_2": JointSpec(effort=2.0, damping=0.05, friction=0.05),  # 锁扣转动关节：最大力矩 2 N·m，阻尼 0.05，摩擦 0.05
        },  # joints 参数结束
        attribution=attribution_text(CAT, SRC, MID, "make_window.py"),  # 生成含来源、许可证与生成脚本的声明文本
    )  # import_model 调用结束


if __name__ == "__main__":  # 作为脚本直接运行时
    main()  # 执行主函数
