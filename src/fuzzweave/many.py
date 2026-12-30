"""Reference-direction NSGA-III and Tchebycheff decomposition."""

from collections.abc import Callable, Sequence
from math import dist, isfinite, sqrt
from random import Random

from .core import _number
from .pareto import Solution, fronts
from .search import Search, Vector
from .strategies import Bounds, box, project, unit


def directions(dim: int, steps: int) -> tuple[Vector, ...]:
    if dim < 2 or steps < 1:
        raise ValueError("invalid simplex")

    def parts(k: int, left: int) -> list[Vector]:
        if k == 1:
            return [(left / steps,)]
        return [
            (a / steps, *rest)
            for a in range(left + 1)
            for rest in parts(k - 1, left - a)
        ]

    return tuple(parts(dim, steps))


def layered(dim: int, outer: int, inner: int) -> tuple[Vector, ...]:
    """Combine boundary directions with a simplex halfway toward the centroid."""
    return tuple(
        dict.fromkeys(
            (
                *directions(dim, outer),
                *(tuple((x + 1 / dim) / 2 for x in r) for r in directions(dim, inner)),
            )
        )
    )


def normalize(pool: list[Solution]) -> list[Vector]:
    """Fit the extreme-point hyperplane in range-scaled coordinates."""
    cols = list(zip(*(p.losses for p in pool), strict=True))
    low = list(map(min, cols))
    spans = [max(c) - min(c) or 1.0 for c in cols]
    rows = [
        tuple((v - l) / d for v, l, d in zip(p.losses, low, spans, strict=True))
        for p in pool
    ]
    n = len(cols)
    matrix = []
    for i in range(n):

        def achievement(v: Vector, axis: int = i) -> float:
            return max(x if j == axis else x * 1e6 for j, x in enumerate(v))

        extreme = min(rows, key=achievement)
        matrix.append([*extreme, 1.0])
    for i in range(n):
        pivot = max((abs(matrix[j][i]), -j) for j in range(i, n))[1] * -1
        matrix[i], matrix[pivot] = matrix[pivot], matrix[i]
        scale = matrix[i][i]
        if abs(scale) < 1e-10:
            return rows
        matrix[i] = [v / scale for v in matrix[i]]
        for j in range(n):
            if j != i:
                matrix[j] = [
                    a - matrix[j][i] * b
                    for a, b in zip(matrix[j], matrix[i], strict=True)
                ]
    weights = [row[-1] for row in matrix]
    if not all(isfinite(w) and 1e-10 < w < 1e10 for w in weights):
        return rows
    return [tuple(x * w for x, w in zip(row, weights, strict=True)) for row in rows]


def _niching(
    pool: list[Solution], refs: tuple[Vector, ...], size: int, rng: Random
) -> list[Solution]:
    selected: list[Solution] = []
    last: tuple[Solution, ...] = ()
    for layer in fronts(pool):
        if len(selected) + len(layer) > size:
            last = layer
            break
        selected.extend(layer)
    if len(selected) == size:
        return selected
    scaled = normalize(selected + list(last))
    vectors = [tuple(x / sqrt(sum(y * y for y in r)) for x in r) for r in refs]
    count = [0] * len(refs)
    candidates: dict[int, list[tuple[float, Solution]]] = {}
    for k, p in enumerate(selected + list(last)):
        v = scaled[k]
        dots = [sum(a * b for a, b in zip(v, r, strict=True)) for r in vectors]
        j = max(range(len(refs)), key=dots.__getitem__)
        if k < len(selected):
            count[j] += 1
        else:
            candidates.setdefault(j, []).append(
                (dist(v, [dots[j] * x for x in vectors[j]]), p)
            )
    while len(selected) < size:
        low = min(count[j] for j in candidates)
        j = rng.choice([j for j in candidates if count[j] == low])
        group = candidates[j]
        item = (
            min(group, key=lambda pair: pair[0]) if not count[j] else rng.choice(group)
        )
        selected.append(item[1])
        group.remove(item)
        if not group:
            del candidates[j]
        count[j] += 1
    return selected


def many(
    objective: Callable[[Vector], Vector],
    bounds: Bounds,
    *,
    method: str,
    config: Search,
    references: Sequence[Vector],
) -> tuple[Solution, ...]:
    refs = tuple(tuple(map(_number, r)) for r in references)
    n = config.population
    if (
        method not in ("nsga3", "moead")
        or config.patience
        or len(refs) != n
        or n < 4
        or any(
            len(r) != len(refs[0]) or not r or min(r) < 0 or abs(sum(r) - 1) > 1e-9
            for r in refs
        )
    ):
        raise ValueError("need one simplex direction per individual")
    limits = box(bounds)
    rng = Random(config.seed)

    def evaluate(v: Vector) -> Solution:
        x = project(v, limits)
        p = Solution(x, objective(x))
        if len(p.losses) != len(refs[0]):
            raise ValueError("direction dimension mismatch")
        return p

    pop = [evaluate(tuple(rng.random() for _ in limits)) for _ in refs]
    ideal = [min(p.losses[j] for p in pop) for j in range(len(refs[0]))]
    near = [sorted(range(n), key=lambda j: dist(r, refs[j])) for r in refs]

    def merit(p: Solution, j: int) -> float:
        return max(
            max(w, 1e-6) * abs(y - v)
            for w, y, v in zip(refs[j], p.losses, ideal, strict=True)
        )

    utility = [1.0] * n
    misses = [0] * n
    for _ in range(1, config.generations):
        children = []
        schedule = list(range(n))
        if method == "moead":
            # Reserve half the budget for uniform exploration.
            schedule = rng.sample(schedule, n // 2) + rng.choices(
                schedule, weights=utility, k=n - n // 2
            )
        for i in schedule:
            width = min(n, max(4, n // 5) + misses[i])
            neighborhood = (
                near[i][:width]
                if method == "moead" and rng.random() < 0.9
                else list(range(n))
            )
            a, b, c = [pop[j].point for j in rng.sample(neighborhood, 3)]
            factor = 0.5 if method == "nsga3" else rng.uniform(0.4, 0.9)
            v = tuple(
                unit(
                    (x - l + factor * (y - z)) / (h - l)
                    + (rng.gauss(0, 0.08) if rng.random() < 1 / len(limits) else 0.0)
                )
                for x, y, z, (l, h) in zip(a, b, c, limits, strict=True)
            )
            child = evaluate(v)
            if method == "nsga3":
                children.append(child)
            else:
                ideal = [min(x, y) for x, y in zip(ideal, child.losses, strict=True)]
                replaced = 0
                for j in rng.sample(neighborhood, len(neighborhood)):
                    if merit(child, j) < merit(pop[j], j):
                        pop[j] = child
                        replaced += 1
                        if replaced == 2:
                            break
                misses[i] = 0 if replaced else misses[i] + 1
                utility[i] = 0.85 * utility[i] + 0.15 * (0.1 + replaced)
        if children:
            pop = _niching(pop + children, refs, n, rng)
    return tuple(dict.fromkeys(fronts(pop)[0]))
