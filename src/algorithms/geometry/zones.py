"""
Geometric utilities for ROI zone checking.
Uses ray casting algorithm for point-in-polygon tests.
"""
from typing import List, Tuple, Optional


def point_in_polygon(px: float, py: float,
                     polygon: List[Tuple[float, float]]) -> bool:
    """
    Ray casting: cast horizontal ray, count edge crossings.
    Odd = inside, Even = outside.
    Works for convex and concave polygons.
    Time: O(n), Space: O(1)
    """
    n = len(polygon)
    if n < 3:
        return False

    inside = False
    x1, y1 = polygon[0]

    for i in range(1, n + 1):
        x2, y2 = polygon[i % n]
        if py > min(y1, y2) and py <= max(y1, y2) and px <= max(x1, x2):
            if y1 != y2:
                x_intersect = (py - y1) * (x2 - x1) / (y2 - y1) + x1
                if y1 == y2 or px <= x_intersect:
                    inside = not inside
        x1, y1 = x2, y2

    return inside


def find_zone_for_point(cx: float, cy: float,
                        zones: List[dict]) -> Optional[str]:
    """Check which zone contains the point. Returns zone_id or None."""
    for zone in zones:
        if point_in_polygon(cx, cy, zone["points"]):
            return zone["zone_id"]
    return None
