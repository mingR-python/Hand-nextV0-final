"""SMEG two-slot toaster (Artiverse toaster/objaverse/37e9755...) -> kitchen/toaster_smeg.

Body collision is seven boxes so the two slots stay open (unscaled metres, link frame): interior
floor z 0.0233, slot walls y = +-0.0286 (outer) / +-0.0072 (divider), slot x [-0.042, 0.0503],
rim z 0.0602. The -x end block is split so the lever knob slit (shell face x -0.0842) stays free.
Lever: prismatic +z, rest 0 = up, pressed at -0.054.
"""  # 模块文档字符串：SMEG 双槽烤面包机，由 Artiverse 模型转换为 kitchen/toaster_smeg 资产

from _common import Box, JointSpec, LinkSpec, OBJECTS_ROOT, attribution_text, find_model_urdf, import_model  # 导入公共工具：盒体/关节/连杆规格、资源根目录、来源声明、URDF 查找与模型导入

CAT, SRC, MID = "toaster", "objaverse", "37e9755326084ef294581d17acdeb4c4"  # Artiverse 类别、来源子集与模型 ID

X0, X1 = -0.0976, 0.0992  # body（机身 x 方向范围，米）
Y = 0.0598  # 机身半深（y 方向，米）
Z0, Z1 = -0.0618, 0.0602  # bottom, rim（机身底部与顶部边框高度，米）
SX0, SX1 = -0.042, 0.0503  # slot span（面包槽 x 方向跨度，米）
ZF = 0.0233  # slot floor（槽底高度，米）
YW, YD = 0.0286, 0.0072  # outer slot wall, divider half-width（外壁与中央隔板的半宽，米）
X_SHELL = -0.0842  # chrome end face at knob height (z 0.0495..0.0618); the knob slit is outside it（杠杆旋钮高度的镀铬端面 x 位置）

BASE_BOXES = [  # 机身碰撞体：七个盒体拼成双槽结构，保持槽口开放
    Box.from_bounds((SX0, -Y, Z0), (SX1, Y, ZF)),  # floor block under the slots（槽下方底板块）
    Box.from_bounds((SX1, -Y, Z0), (X1, Y, Z1)),  # +x end block (dial side)（+x 端块，旋钮一侧）
    Box.from_bounds((X0, -Y, Z0), (SX0, Y, 0.0)),  # -x end block, low（-x 端块下半部分）
    Box.from_bounds((X_SHELL, -Y, 0.0), (SX0, Y, Z1)),  # -x end block, high (knob slit free)（-x 端块上半部分，为旋钮滑槽留空）
    Box.from_bounds((SX0, YW, ZF), (SX1, Y, Z1)),  # +y side wall（+y 侧壁）
    Box.from_bounds((SX0, -Y, ZF), (SX1, -YW, Z1)),  # -y side wall（-y 侧壁）
    Box.from_bounds((SX0, -YD, ZF), (SX1, YD, Z1)),  # divider（中央隔板）
]  # BASE_BOXES 列表结束


def main() -> None:  # 主函数：生成烤面包机资产文件
    import_model(  # 调用模型导入函数，写出 URDF、网格、碰撞体与来源声明
        find_model_urdf(CAT, SRC, MID),  # 在 Artiverse 数据集中查找源 URDF 路径
        OBJECTS_ROOT / "kitchen" / "toaster_smeg",  # 输出目录：objects/kitchen/toaster_smeg
        "toaster_smeg",  # 输出资产名称
        links={  # 各连杆的物理与碰撞规格
            "link_1_base": LinkSpec(mass=1.5, collision="primitives", primitives=BASE_BOXES),  # 机身：质量 1.5 kg，使用七个基础盒体碰撞
            "link_4_rotary_dial": LinkSpec(mass=0.02, collision="hull"),  # 旋转旋钮：质量 0.02 kg，单个视觉凸包碰撞
            "link_5_lever": LinkSpec(mass=0.02, collision="hull"),  # 下压杠杆：质量 0.02 kg，单个视觉凸包碰撞
        },  # links 参数结束
        joints={  # 各关节规格
            "joint_5_to_1": JointSpec(lower=-0.054, upper=0.0, effort=100.0, damping=2.0, friction=2.0),  # 杠杆移动关节：行程 -0.054~0 m（0 为抬起，-0.054 为按下），最大力 100 N
            "joint_4_to_1": JointSpec(effort=5.0, damping=0.05, friction=0.05),  # 旋钮转动关节：最大力矩 5 N·m，阻尼 0.05，摩擦 0.05
        },  # joints 参数结束
        attribution=attribution_text(CAT, SRC, MID, "make_toaster_smeg.py"),  # 生成含来源、许可证与生成脚本的声明文本
    )  # import_model 调用结束


if __name__ == "__main__":  # 作为脚本直接运行时
    main()  # 执行主函数
