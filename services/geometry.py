from collections.abc import Sequence

Point = tuple[float, float]
EPSILON = 1e-9


def side(a: Point, b: Point, p: Point) -> float:
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def on_segment(p: Point, a: Point, b: Point) -> bool:
    return abs(side(a, b, p)) <= EPSILON and all(
        min(x, y) - EPSILON <= n <= max(x, y) + EPSILON for x, y, n in zip(a, b, p)
    )


def intersects(a: Point, b: Point, c: Point, d: Point) -> bool:
    if (
        on_segment(c, a, b)
        or on_segment(d, a, b)
        or on_segment(a, c, d)
        or on_segment(b, c, d)
    ):
        return True
    return side(a, b, c) * side(a, b, d) < 0 and side(c, d, a) * side(c, d, b) < 0


def validate_polygon(points: Sequence[Point]) -> None:
    n = len(points)
    if len(set(points)) != n:
        raise ValueError("Each vertex must be distinct")
    for i, a in enumerate(points):
        b = points[(i + 1) % n]
        if on_segment(points[i - 1], a, b) or on_segment(b, points[i - 1], a):
            raise ValueError("Adjacent edges cannot overlap")
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            if intersects(a, b, points[j], points[(j + 1) % n]):
                raise ValueError("Polygon edges cannot cross")
    if (
        abs(sum(side((0, 0), points[i - 1], p) for i, p in enumerate(points)))
        <= EPSILON
    ):
        raise ValueError("Polygon area must be positive")


def point_inside_polygon(px: float, py: float, poly: Sequence[Point]) -> bool:
    """Ray casting with an explicit inclusive boundary on every edge."""
    inside = False
    for i, b in enumerate(poly):
        a = poly[i - 1]
        if on_segment((px, py), a, b):
            return True
        if (a[1] > py) != (b[1] > py):
            if px < (b[0] - a[0]) * (py - a[1]) / (b[1] - a[1]) + a[0]:
                inside = not inside
    return inside
