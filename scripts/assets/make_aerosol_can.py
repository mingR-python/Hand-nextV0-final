"""Aerosol spray can with a push head (Artiverse aerosol_can/objaverse/ef58952...) -> tools/aerosol_can.

Container o 9.6 x 19.7 cm (z [-0.118, 0.079]); head prismatic along -z, rest 0, pressed at +0.009.
The head meshes are widened 1.3x about the can axis (o 2.4 -> 3.2 cm, same height) so a finger presses it;
nozzle outlet on the head at ~(0, -0.0117, 0.104), spraying toward -y (link frame).
"""  # 模块文档字符串：带按压头的气雾喷罐，由 Artiverse 模型转换为 tools/aerosol_can 资产

from _common import JointSpec, LinkSpec, OBJECTS_ROOT, attribution_text, find_model_urdf, import_model  # 导入公共工具：关节/连杆规格、资源根目录、来源声明、URDF 查找与模型导入

CAT, SRC, MID = "aerosol_can", "objaverse", "ef58952aec3b4a93a514f5fff5607d1a"  # Artiverse 类别、来源子集与模型 ID


def main() -> None:  # 主函数：生成气雾罐资产文件
    import_model(  # 调用模型导入函数，写出 URDF、网格、碰撞体与来源声明
        find_model_urdf(CAT, SRC, MID),  # 在 Artiverse 数据集中查找源 URDF 路径
        OBJECTS_ROOT / "tools" / "aerosol_can",  # 输出目录：objects/tools/aerosol_can
        "aerosol_can",  # 输出资产名称
        links={  # 各连杆的物理与碰撞规格
            "link_1_container": LinkSpec(mass=2.31, collision="merged_hull", com=(None, None, -0.045)),  # 0.79 kg at the env's 0.7 scale, COM below the hull centroid (-0.026)（罐体：质量 2.31 kg，合并凸包碰撞，质心相对凸包中心下移 0.045 m）
            "link_2_head": LinkSpec(mass=0.02, collision="merged_hull", mesh_scale=(1.3, 1.3, 1.0)),  # 按压头：质量 0.02 kg，网格沿 x/y 放大 1.3 倍、z 不变，便于手指按压
        },  # links 参数结束
        joints={"joint_2_to_1": JointSpec(lower=0.0, upper=0.009, effort=20.0, damping=2.0, friction=0.2)},  # 按压头移动关节：行程 0~0.009 m（静止 0，按下 0.009），最大力 20 N，阻尼 2.0，摩擦 0.2
        attribution=attribution_text(CAT, SRC, MID, "make_aerosol_can.py"),  # 生成含来源、许可证与生成脚本的声明文本
    )  # import_model 调用结束


if __name__ == "__main__":  # 作为脚本直接运行时
    main()  # 执行主函数
