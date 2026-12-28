"""HandV1 感知守卫：区分「真物体」与「机械臂/阴影误检」。

═══════════════════════════════════════════════════════════════
问题（帧图 + 检测日志实测）
═══════════════════════════════════════════════════════════════

场景只有 3 个物体（品红立方体 / 青色球 / 黄色圆柱），
但机械臂开始运动后，检测器每帧报出 8~9 个「物体」。

原因：perceive_shape_shade 的深度带是 table_z+8mm ~ table_z+120mm，
机械臂下探时手指恰好落在该高度带，且高饱和材质通过了
(S>80)&(V>50) 的颜色过滤，于是被当成物体。

后果：任何基于「重新检测物体位置」的闭环修复都会认错目标，
实测把 4mm 的真实漂移测成 810mm。

═══════════════════════════════════════════════════════════════
修复
═══════════════════════════════════════════════════════════════

开局（机械臂在观察位、视野干净）时给每个物体建立指纹：
形状 + 世界坐标 + 像素框尺寸 + 亮度。

后续检测只接受能跟指纹对上的：
  · 形状一致
  · 位置偏移 < 阈值
  · 像素框尺寸变化 < 阈值（机械臂误检的框通常明显不同）

对不上的一律丢弃，避免把手指当成物体。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Fingerprint:
    """一个已确认物体的特征。"""

    class_id: int
    position: np.ndarray  # 开局世界坐标（float64, 3）
    bbox: tuple[int, int, int, int]  # 开局像素框
    value: float  # 开局亮度


@dataclass
class PerceptionGuard:
    """按开局指纹过滤运动中的检测结果。"""

    max_shift_m: float = 0.15  # 允许的世界坐标偏移
    max_bbox_ratio: float = 1.8  # 像素框尺寸允许的最大倍数
    max_value_delta: float = 70.0  # 亮度允许的最大变化（HSV V, 0~255）
    prints: list[Fingerprint] = field(default_factory=list)
    rejections: int = 0  # 累计拒绝数（诊断用）
    acceptances: int = 0  # 累计接受数

    def calibrate(self, detections) -> None:
        """用开局检测建立指纹。机械臂此时在观察位，视野干净。"""
        self.prints = [
            Fingerprint(
                class_id=int(det.class_id),
                position=np.asarray(det.position_m, dtype=np.float64),
                bbox=tuple(int(v) for v in det.bbox_px),
                value=float(getattr(det, "value", -1.0)),
            )
            for det in detections
            if det.position_m is not None
        ]

    @staticmethod
    def _bbox_size(bbox) -> tuple[int, int]:
        return int(bbox[2]), int(bbox[3])

    def match(self, detections) -> list:
        """返回能跟指纹对上的检测，其余丢弃。"""
        if not self.prints:
            return list(detections)

        kept = []
        for det in detections:
            if det.position_m is None:
                continue
            pos = np.asarray(det.position_m, dtype=np.float64)
            bbox = tuple(int(v) for v in det.bbox_px)
            w, h = self._bbox_size(bbox)
            value = float(getattr(det, "value", -1.0))

            best = None
            for fp in self.prints:
                if fp.class_id != int(det.class_id):
                    continue
                shift = float(np.linalg.norm(pos[:2] - fp.position[:2]))
                if shift > self.max_shift_m:
                    continue
                fw, fh = self._bbox_size(fp.bbox)
                if fw <= 0 or fh <= 0:
                    continue
                ratio = max(w / fw, fw / w, h / fh, fh / h)
                if ratio > self.max_bbox_ratio:
                    continue
                if fp.value > 0 and value > 0 and abs(value - fp.value) > self.max_value_delta:
                    continue
                score = shift + 0.05 * (ratio - 1.0)
                if best is None or score < best[0]:
                    best = (score, fp)

            if best is None:
                self.rejections += 1
                continue
            # 命中后更新指纹位置，跟踪物体被推动的过程
            best[1].position = pos.copy()
            self.acceptances += 1
            kept.append(det)

        return kept

    def stats(self) -> dict:
        total = self.acceptances + self.rejections
        return {
            "accepted": self.acceptances,
            "rejected": self.rejections,
            "reject_rate": self.rejections / total if total else 0.0,
        }
