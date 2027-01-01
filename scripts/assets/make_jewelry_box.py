"""Hinged jewelry box (Artiverse jewelry_box/3dw/b392fb6...) -> task/jewelry_box.

Box 25 x 15.6 x 12.7 cm; cavity x +-0.1094, y +-0.0625, floor z -0.0479, rim z 0.0459 (link frame).
Lid hinge at the +y back edge (axis -x), 0 = closed, pi/2 = open. Collision: floor + four wall boxes
and a lid slab.
"""  # 模块文档字符串：带铰链的首饰盒，由 Artiverse 模型转换为 task/jewelry_box 资产

from _common import Box, JointSpec, LinkSpec, OBJECTS_ROOT, attribution_text, find_model_urdf, import_model  # 导入公共工具：盒体/关节/连杆规格、资源根目录、来源声明、URDF 查找与模型导入

CAT, SRC, MID = "jewelry_box", "3dw", "b392fb6d154df66bd1fba39ed6bb3f3f"  # Artiverse 类别、来源子集与模型 ID

XO, YO, XI, YI = 0.125, 0.0781, 0.1094, 0.0625  # 盒体外半宽/外半深与内腔半宽/内腔半深（米）
Z0, ZF, ZR, ZT = -0.0635, -0.0479, 0.0459, 0.0635  # 底面、内底、盒口、顶面高度（米，连杆坐标系）
LID_ORIGIN = (-0.00248282, 0.06093833, 0.04589844)  # 盒盖铰链在连杆坐标系中的原点（米）

BASE_BOXES = [  # 盒身碰撞体：由底板与四面侧壁组成的盒体列表
    Box.from_bounds((-XO, -YO, Z0), (XO, YO, ZF)),  # floor（底板）
    Box.from_bounds((-XO, -YO, ZF), (-XI, YO, ZR)),  # -x wall（-x 侧壁）
    Box.from_bounds((XI, -YO, ZF), (XO, YO, ZR)),  # +x wall（+x 侧壁）
    Box.from_bounds((-XI, -YO, ZF), (XI, -YI, ZR)),  # -y wall（-y 侧壁）
    Box.from_bounds((-XI, YI, ZF), (XI, YO, ZR)),  # +y wall (hinge side)（+y 铰链侧壁）
]  # BASE_BOXES 列表结束
LID_BOX = Box.from_bounds(  # 盒盖碰撞体：相对铰链原点平移到盒盖坐标系
    (-XO - LID_ORIGIN[0], -YO - LID_ORIGIN[1], ZR - LID_ORIGIN[2]),  # 盒盖包围盒最小角（扣除铰链原点偏移）
    (XO - LID_ORIGIN[0], YO - LID_ORIGIN[1], ZT - LID_ORIGIN[2]),  # 盒盖包围盒最大角（扣除铰链原点偏移）
)  # 盒盖板碰撞盒构造结束


def main() -> None:  # 主函数：生成首饰盒资产文件
    import_model(  # 调用模型导入函数，写出 URDF、网格、碰撞体与来源声明
        find_model_urdf(CAT, SRC, MID),  # 在 Artiverse 数据集中查找源 URDF 路径
        OBJECTS_ROOT / "task" / "jewelry_box",  # 输出目录：objects/task/jewelry_box
        "jewelry_box",  # 输出资产名称
        links={  # 各连杆的物理与碰撞规格
            "link_1_base": LinkSpec(mass=1.0, collision="primitives", primitives=BASE_BOXES),  # 盒身：质量 1.0 kg，使用基础几何体碰撞（底板+四壁）
            "link_2_lid": LinkSpec(mass=0.25, collision="primitives", primitives=[LID_BOX]),  # 盒盖：质量 0.25 kg，单块板体碰撞
        },  # links 参数结束
        joints={"joint_2_to_1": JointSpec(effort=20.0, damping=0.1, friction=0.2)},  # 盒盖铰链关节：最大力 20 N·m，阻尼 0.1，摩擦 0.2（转角 0 关闭、pi/2 打开）
        attribution=attribution_text(CAT, SRC, MID, "make_jewelry_box.py"),  # 生成含来源、许可证与生成脚本的声明文本
    )  # import_model 调用结束


if __name__ == "__main__":  # 作为脚本直接运行时
    main()  # 执行主函数
