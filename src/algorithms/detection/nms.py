"""
Non-Maximum Suppression and IoU computation.

IoU (Intersection over Union) measures bounding box overlap.
NMS removes duplicate detections for the same object.
"""
from typing import List, Dict
from src.models import BBox


def compute_iou(a: BBox, b: BBox) -> float:
    """
    Intersection over Union between two bounding boxes.
    Time: O(1), Space: O(1)
    """
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)

    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0

    intersection = (ix2 - ix1) * (iy2 - iy1)
    union = a.area + b.area - intersection
    return intersection / union if union > 0 else 0.0


def non_maximum_suppression(detections: List[BBox],
                            iou_threshold: float = 0.45) -> List[BBox]:
    """
    Greedy NMS. Sort by confidence, keep highest, suppress overlapping.
    Time: O(n²), Space: O(n)
    """
    if not detections:
        return []

    dets = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: List[BBox] = []

    while dets:
        best = dets.pop(0)
        kept.append(best)
        dets = [d for d in dets if compute_iou(best, d) < iou_threshold]

    return kept


def batched_nms(detections: List[BBox],
                iou_threshold: float = 0.45) -> List[BBox]:
    """Class-aware NMS — runs NMS independently per class."""
    by_class: Dict[int, List[BBox]] = {}
    for d in detections:
        by_class.setdefault(d.class_id, []).append(d)

    results: List[BBox] = []
    for cls_dets in by_class.values():
        results.extend(non_maximum_suppression(cls_dets, iou_threshold))
    return results
