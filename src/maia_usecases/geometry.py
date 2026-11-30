"""Plain 2D geometry on pixel coordinates: sides of a line, segment crossing, point in polygon."""

from __future__ import annotations

from collections.abc import Sequence

Pt = tuple[float, float]


def to_px(points: Sequence[Pt], width: int, height: int) -> list[Pt]:
    return [(x * width, y * height) for x, y in points]


def cross(a: Pt, b: Pt, p: Pt) -> float:
    """> 0 when p is on one side of a->b, < 0 on the other, 0 on the line."""
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def side(a: Pt, b: Pt, p: Pt) -> int:
    c = cross(a, b, p)
    return (c > 0) - (c < 0)


def segments_cross(p1: Pt, p2: Pt, a: Pt, b: Pt) -> bool:
    """True when the move p1->p2 passes through the segment a-b (touching an end counts)."""
    d1, d2 = cross(a, b, p1), cross(a, b, p2)
    d3, d4 = cross(p1, p2, a), cross(p1, p2, b)
    if ((d1 > 0) != (d2 > 0)) and d1 != 0 and d2 != 0 and ((d3 > 0) != (d4 > 0) or d3 == 0 or d4 == 0):
        return True
    return d2 == 0 and min(a[0], b[0]) <= p2[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= p2[1] <= max(a[1], b[1])


def inside(polygon: Sequence[Pt], p: Pt) -> bool:
    """Ray casting; points on an edge may go either way."""
    x, y = p
    n, hit = len(polygon), False
    for i in range(n):
        (x1, y1), (x2, y2) = polygon[i], polygon[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            hit = not hit
    return hit


def anchor(box: Sequence[float], where: str = "bottom") -> Pt:
    """The point of a box that crosses lines: the feet (bottom centre) or the centre."""
    x1, y1, x2, y2 = box[:4]
    return ((x1 + x2) / 2, y2 if where == "bottom" else (y1 + y2) / 2)
