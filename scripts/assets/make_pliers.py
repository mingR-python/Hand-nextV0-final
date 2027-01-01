"""Pliers (Artiverse pliers/3dw/ee3229d...) -> tools/pliers.

11.3 x 19.1 x 2.7 cm lying flat (thin axis z). Root is the pivot screw with two legs and a jaw. The
legs' revolute joints are frozen: the task only grasps and places the pliers, and the two legs' CoACD
pieces overlap at the pivot (Artiverse's closed pose), which as separate bodies produced permanent
self-collision kicks. Legs are CoACD-decomposed (bent bars).
"""  # 模块文档字符串：钳子模型，由 Artiverse 模型转换为 tools/pliers 资产

from _common import JointSpec, LinkSpec, OBJECTS_ROOT, attribution_text, find_model_urdf, import_model  # 导入公共工具：关节/连杆规格、资源根目录、来源声明、URDF 查找与模型导入

CAT, SRC, MID = "pliers", "3dw", "ee3229daab48b2f3bfa59e044d401be9"  # Artiverse 类别、来源子集与模型 ID


def main() -> None:  # 主函数：生成钳子资产文件
    import_model(  # 调用模型导入函数，写出 URDF、网格、碰撞体与来源声明
        find_model_urdf(CAT, SRC, MID),  # 在 Artiverse 数据集中查找源 URDF 路径
        OBJECTS_ROOT / "tools" / "pliers",  # 输出目录：objects/tools/pliers
        "pliers",  # 输出资产名称
        links={  # 各连杆的物理与碰撞规格
            "link_5_screw": LinkSpec(mass=0.01, collision="none"),  # sits inside the legs（转轴螺钉：质量 0.01 kg，无碰撞体，藏在两条腿内部）
            "link_6_leg": LinkSpec(mass=0.10, collision="coacd", coacd_threshold=0.04, coacd_max_hulls=6),  # 腿杆：质量 0.10 kg，CoACD 分解阈值 0.04、最多 6 个凸包
            "link_8_handle": LinkSpec(mass=0.10, collision="coacd", coacd_threshold=0.04, coacd_max_hulls=6),  # 手柄：质量 0.10 kg，CoACD 分解阈值 0.04、最多 6 个凸包
            "link_7_jaw": LinkSpec(mass=0.03, collision="merged_hull"),  # 钳口：质量 0.03 kg，使用合并凸包碰撞
        },  # links 参数结束
        joints={  # 各关节规格
            "joint_6_to_5": JointSpec(type="fixed"),  # 腿杆与螺钉之间固定（冻结旋转，避免自碰撞抖动）
            "joint_8_to_5": JointSpec(type="fixed"),  # 手柄与螺钉之间固定（冻结旋转）
        },  # joints 参数结束
        attribution=attribution_text(CAT, SRC, MID, "make_pliers.py"),  # 生成含来源、许可证与生成脚本的声明文本
    )  # import_model 调用结束


if __name__ == "__main__":  # 作为脚本直接运行时
    main()  # 执行主函数
