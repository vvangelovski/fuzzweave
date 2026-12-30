"""Alternative survivor selection for bounded multi-objective search."""

from collections.abc import Callable, Iterable, Sequence
from math import acos, dist, floor, hypot, sqrt
from random import Random

from .core import _number
from .many import normalize
from .pareto import Solution, _vary, area, dominates, fronts
from .search import Search, Vector
from .strategies import Bounds, box, project


def archive(items: Iterable[Solution], epsilon: float) -> tuple[Solution, ...]:
    """One representative nearest the lower corner of each nondominated box."""
    if _number(epsilon) <= 0:
        raise ValueError("positive epsilon required")
    cells: dict[Solution, tuple[float, Solution]] = {}
    for p in items:
        scaled = tuple(x / epsilon for x in p.losses)
        key = Solution((), tuple(map(floor, scaled)), p.violation)
        d = dist(scaled, key.losses)
        if key not in cells or d < cells[key][0]:
            cells[key] = (d, p)
    return tuple(cells[k][1] for k in fronts(cells)[0]) if cells else ()


def _spea(pool: list[Solution], n: int) -> list[Solution]:
    strength = [sum(dominates(p, q) for q in pool) for p in pool]
    raw = [
        sum(s for q, s in zip(pool, strength, strict=True) if dominates(q, p))
        for p in pool
    ]
    distances = [[dist(p.losses, q.losses) for q in pool] for p in pool]
    ids = [i for i, r in enumerate(raw) if not r]
    if len(ids) < n:
        k = int(sqrt(len(pool)))
        ids = sorted(
            range(len(pool)), key=lambda i: raw[i] + 1 / (2 + sorted(distances[i])[k])
        )[:n]
    while len(ids) > n:
        ids.remove(min(ids, key=lambda i: sorted(distances[i][j] for j in ids)))
    return [pool[i] for i in ids]


def _sms(pool: list[Solution], n: int) -> list[Solution]:
    selected: list[Solution] = []
    for layer in fronts(pool):
        group = list(layer)
        while len(group) + len(selected) > n:
            x, y = zip(*(p.losses for p in group), strict=True)
            ref = (
                max(x) + max(1.0, max(x) - min(x)),
                max(y) + max(1.0, max(y) - min(y)),
            )
            i = max(
                range(len(group)), key=lambda j: area(group[:j] + group[j + 1 :], ref)
            )
            group.pop(i)
        selected.extend(group)
        if len(selected) == n:
            break
    return selected


def _angle(a: Vector, b: Vector) -> float:
    return acos(
        min(
            1.0,
            max(
                -1.0,
                sum(x * y for x, y in zip(a, b, strict=True))
                / ((hypot(*a) or 1) * hypot(*b)),
            ),
        )
    )


def _rvea(
    pool: list[Solution], n: int, refs: Sequence[Vector], progress: float
) -> list[Solution]:
    gaps = [
        min(_angle(a, b) for j, b in enumerate(refs) if i != j)
        for i, a in enumerate(refs)
    ]
    groups: list[list[tuple[float, int]]] = [[] for _ in refs]
    for k, v in enumerate(normalize(pool)):
        angles = [_angle(v, r) for r in refs]
        i = angles.index(min(angles))
        groups[i].append(
            (
                hypot(*v)
                * (1 + len(v) * progress**2 * angles[i] / max(1e-12, gaps[i])),
                k,
            )
        )
    ordered = sorted(
        (rank, score, k) for g in groups for rank, (score, k) in enumerate(sorted(g))
    )
    return [pool[k] for _, _, k in ordered[:n]]


def optimize(
    objective: Callable[[Vector], Vector],
    bounds: Bounds,
    *,
    config: Search,
    method: str,
    references: Sequence[Vector] = (),
) -> tuple[Solution, ...]:
    """SPEA2, steady-state biobjective SMS-EMOA or fixed-direction RVEA."""
    n = config.population
    if method not in ("spea2", "sms", "rvea") or config.patience or n < 2:
        raise ValueError("invalid strategy or budget")
    if method == "rvea" and (
        len(references) != n
        or any(
            not r or min(map(_number, r)) < 0 or abs(sum(r) - 1) > 1e-9
            for r in references
        )
    ):
        raise ValueError("one simplex reference per individual required")
    limits = box(bounds)
    rng = Random(config.seed)

    def evaluate(u: Vector) -> Solution:
        x = project(u, limits)
        p = Solution(x, objective(x))
        if (method == "sms" and len(p.losses) != 2) or (
            method == "rvea" and any(len(r) != len(p.losses) for r in references)
        ):
            raise ValueError("objective dimension mismatch")
        return p

    pop = [evaluate(tuple(rng.random() for _ in limits)) for _ in range(n)]

    def parent(group: list[Solution]) -> Vector:
        p = rng.choice(group)
        return tuple(
            (x - l) / (h - l) for x, (l, h) in zip(p.point, limits, strict=True)
        )

    for epoch in range(1, config.generations):
        children = []
        for _ in range(n):
            child = evaluate(_vary(parent(pop), parent(pop), rng))
            if method == "sms":
                pop = _sms([*pop, child], n)
            else:
                children.append(child)
        if method == "spea2":
            pop = _spea(pop + children, n)
        elif method == "rvea":
            pop = _rvea(pop + children, n, references, epoch / (config.generations - 1))
    return tuple(dict.fromkeys(fronts(pop)[0]))
