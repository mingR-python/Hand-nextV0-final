"""分类落点和物理放置判据。"""

import numpy as np  # 数值计算库

PLACEMENT_EXTENTS = (0.065, 0.103)  # 双物体放置区半尺寸（x 半宽, y 半宽）
SLOT_OFFSET_M = 0.047  # 双落点相对放置区中心的 y 向偏移（米）
THREE_OBJECT_EXTENTS = (0.065, 0.135)  # 三物体放置区半尺寸
THREE_OBJECT_SLOT_SPACING_M = 0.090  # 三落点之间的间距（米，加大以避免机械臂蹭到相邻物体）
MAX_SETTLED_SPEED_MPS = 0.02  # 判定静置的最大速度（米/秒）
TABLE_CONTACT_TOLERANCE_M = 0.007  # 判定落桌的高度容差（米）
SLOT_EXTENTS = (0.062, 0.045)  # 颜色槽判定容差（与相邻槽不重叠的上限）
PLATE_EXTENTS = (0.055, 0.035)  # 色板实体的视觉半尺寸（略小于判定容差）


def placement_slots(center, *, instances=2):
    """沿色块长边布置两个或三个落点。"""
    if instances == 3:  # 三物体放置区
        offsets = (-THREE_OBJECT_SLOT_SPACING_M, 0, THREE_OBJECT_SLOT_SPACING_M)  # 三个落点沿 y 等距分布
    elif instances == 2:  # 双物体放置区
        offsets = (-SLOT_OFFSET_M, SLOT_OFFSET_M)  # 两个落点沿 y 对称分布
    else:  # 其他数量不支持
        raise ValueError("每个分类区域支持两个或三个落点。")  # 报错
    slots = np.broadcast_to(np.asarray(center, dtype=float), (instances, 3)).copy()  # 复制中心坐标到每个落点
    slots[:, 1] += offsets  # 在 y 方向加上各落点偏移
    return slots  # 返回落点坐标数组


def placed_center_in_slot(bounds, velocity, contacts, object_xy, center_xy, extents, table_z):
    """颜色槽判定：松手、静置、贴桌，且物体中心落在槽中心容差内。"""
    lower, _upper = np.asarray(bounds)  # 解包包围盒
    center = np.asarray(center_xy)  # 槽中心
    position = np.asarray(object_xy)  # 物体中心
    return bool(  # 返回是否满足槽位条件
        contacts == 0  # 已松手
        and np.linalg.norm(velocity) <= MAX_SETTLED_SPEED_MPS  # 已静置
        and abs(lower[2] - table_z) <= TABLE_CONTACT_TOLERANCE_M  # 底面贴桌
        and np.all(np.abs(position - center) <= np.asarray(extents))  # 中心在容差内
    )


def placed_in_zone(bounds, velocity, contacts, center_xy, extents, table_z):
    """物体须松手、静置在桌面上，整件落在正确色块的边界内。"""
    lower, upper = np.asarray(bounds)  # 解包物体包围盒下界与上界
    center = np.asarray(center_xy)  # 放置区中心坐标转为数组
    return bool(  # 返回是否同时满足所有放置条件
        contacts == 0  # 手指已完全松开（无接触）
        and np.linalg.norm(velocity) <= MAX_SETTLED_SPEED_MPS  # 物体速度足够慢（已静置）
        and abs(lower[2] - table_z) <= TABLE_CONTACT_TOLERANCE_M  # 物体底面贴桌
        and np.all(lower[:2] >= center - extents)  # 底面左下角在边界内
        and np.all(upper[:2] <= center + extents)  # 顶面右上角在边界内
    )
