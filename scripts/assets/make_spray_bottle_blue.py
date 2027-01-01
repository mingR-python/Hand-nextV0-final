"""Trigger spray bottle (Artiverse spray_bottle/objaverse_xl/745b733...) -> tools/spray_bottle_blue.

Bottle 9.2 x 7.8 x 25 cm (z [-0.125, 0.125]). The head's screw joint and the nozzle joint are frozen;
only the trigger ``joint_2_to_3`` moves (0 = released, 0.3927 = pulled). Nozzle at
(-0.0358, -0.0182, 0.1182) in the container frame, spraying along (-0.887, -0.462, 0).

The container is a full bottle: 0.9 kg with its centre of mass 30 % up from the base (z -0.06, the
hull's is -0.034) so the standing bottle survives nudges; ~0.5 kg total once the env scales it by 0.8.
"""  # 模块文档字符串：带扳机喷头的喷雾瓶，由 Artiverse 模型转换为 tools/spray_bottle_blue 资产

from _common import JointSpec, LinkSpec, OBJECTS_ROOT, attribution_text, find_model_urdf, import_model  # 导入公共工具：关节/连杆规格、资源根目录、来源声明、URDF 查找与模型导入

CAT, SRC, MID = "spray_bottle", "objaverse_xl", "745b7335cb77ce1b58ec5637ba29072a94d0337acb5185ecac7b56b9d1242808"  # Artiverse 类别、来源子集与模型 ID


def main() -> None:  # 主函数：生成喷雾瓶资产文件
    import_model(  # 调用模型导入函数，写出 URDF、网格、碰撞体与来源声明
        find_model_urdf(CAT, SRC, MID),  # 在 Artiverse 数据集中查找源 URDF 路径
        OBJECTS_ROOT / "tools" / "spray_bottle_blue",  # 输出目录：objects/tools/spray_bottle_blue
        "spray_bottle_blue",  # 输出资产名称
        links={  # 各连杆的物理与碰撞规格
            "link_1_container": LinkSpec(mass=0.9, collision="merged_hull", com=(None, None, -0.06)),  # 瓶身：质量 0.9 kg，质心下移到 z=-0.06 m（约瓶底上 30%）以保持稳定
            "link_3_head": LinkSpec(mass=0.05, collision="merged_hull"),  # 喷头：质量 0.05 kg，合并凸包碰撞
            "link_2_handle": LinkSpec(mass=0.02, collision="merged_hull"),  # 扳机：质量 0.02 kg，合并凸包碰撞
            "link_4_nozzle": LinkSpec(mass=0.005, collision="merged_hull"),  # 喷嘴：质量 0.005 kg，合并凸包碰撞
        },  # links 参数结束
        joints={  # 各关节规格
            "joint_3_to_1": JointSpec(type="fixed"),  # 喷头与瓶身之间固定（冻结螺纹关节）
            "joint_4_to_3": JointSpec(type="fixed"),  # 喷嘴与喷头之间固定（冻结）
            "joint_2_to_3": JointSpec(lower=0.0, upper=0.3927, effort=5.0, damping=0.02, friction=0.01),  # 扳机转动关节：行程 0~0.3927 rad（约 22.5°），最大力矩 5 N·m，阻尼 0.02，摩擦 0.01
        },  # joints 参数结束
        attribution=attribution_text(CAT, SRC, MID, "make_spray_bottle_blue.py"),  # 生成含来源、许可证与生成脚本的声明文本
    )  # import_model 调用结束


if __name__ == "__main__":  # 作为脚本直接运行时
    main()  # 执行主函数
