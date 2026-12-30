"""Feasibility-first NSGA-II and exact dominated area for two losses."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from math import inf
from random import Random

from .core import _number
from .search import Search, Vector
from .strategies import Bounds, box, project, unit


@dataclass(frozen=True, slots=True)
class Solution:
    point: Vector
    losses: Vector
    violation: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "point", tuple(map(_number, self.point)))
        object.__setattr__(self, "losses", tuple(map(_number, self.losses)))
        if not self.losses or _number(self.violation) < 0:
            raise ValueError("invalid solution")


def dominates(a: Solution, b: Solution) -> bool:
    if len(a.losses) != len(b.losses):
        raise ValueError("dimension mismatch")
    if a.violation != b.violation:
        return a.violation < b.violation
    return a.losses != b.losses and all(
        x <= y for x, y in zip(a.losses, b.losses, strict=True)
    )


def fronts(items: Iterable[Solution]) -> tuple[tuple[Solution, ...], ...]:
    rows = list(items)
    if rows and all(len(r.losses) == 2 for r in rows):
        # Each violation class dominates every later class. Within a class
        # a prefix maximum over the second objective gives the next rank.
        from itertools import groupby

        layers: list[tuple[Solution, ...]] = []
        for _, group in groupby(
            sorted(rows, key=lambda p: p.violation), key=lambda p: p.violation
        ):
            block = list(group)
            ys = {v: i + 1 for i, v in enumerate(sorted({r.losses[1] for r in block}))}
            tree = [0] * (len(ys) + 1)
            ranks = {}
            for pair in sorted({r.losses for r in block}):
                k = ys[pair[1]]
                rank = 0
                while k:
                    rank = max(rank, tree[k])
                    k -= k & -k
                ranks[pair] = rank
                k = ys[pair[1]]
                while k < len(tree):
                    tree[k] = max(tree[k], rank + 1)
                    k += k & -k
            bins: list[list[Solution]] = [[] for _ in range(max(ranks.values()) + 1)]
            for r in block:
                bins[ranks[r.losses]].append(r)
            layers.extend(tuple(b) for b in bins)
        return tuple(layers)
    edges: list[list[int]] = [[] for _ in rows]
    counts = [0] * len(rows)
    for i, a in enumerate(rows):
        for j in range(i):
            if dominates(a, rows[j]):
                edges[i].append(j)
                counts[j] += 1
            elif dominates(rows[j], a):
                edges[j].append(i)
                counts[i] += 1
    level = [i for i, c in enumerate(counts) if not c]
    out = []
    while level:
        out.append(tuple(rows[i] for i in level))
        following = []
        for i in level:
            for j in edges[i]:
                counts[j] -= 1
                if not counts[j]:
                    following.append(j)
        level = following
    return tuple(out)


def crowding(front: tuple[Solution, ...]) -> Vector:
    scores = [0.0] * len(front)
    for values in zip(*(x.losses for x in front), strict=True):
        order = sorted(range(len(values)), key=values.__getitem__)
        span = values[order[-1]] - values[order[0]]
        if span == 0:
            continue
        scores[order[0]] = scores[order[-1]] = inf
        for k in range(1, len(order) - 1):
            scores[order[k]] += (values[order[k + 1]] - values[order[k - 1]]) / span
    return tuple(scores)


def area(items: Iterable[Solution], reference: tuple[float, float]) -> float:
    """2D hypervolume. Skip infeasible points and points beyond the reference."""
    right, top = map(_number, reference)
    total = 0.0
    for x, y in sorted(p.losses for p in items if not p.violation):
        if x < right and y < top:
            total += (right - x) * (top - y)
            top = y
    return total


def nsga2(
    objective: Callable[[Vector], Vector],
    bounds: Bounds,
    *,
    config: Search,
    constraints: Iterable[Callable[[Vector], float]] = (),
) -> tuple[Solution, ...]:
    """Inequalities return residuals <= 0 for feasible points."""
    if config.patience is not None:
        raise ValueError("multi-objective patience is undefined")
    limits = box(bounds)
    tests = tuple(constraints)
    rng = Random(config.seed)

    def evaluate(u: Vector) -> Solution:
        x = project(u, limits)
        return Solution(x, objective(x), sum(max(0.0, _number(g(x))) for g in tests))

    def normalize(p: Solution) -> Vector:
        return tuple(
            (x - a) / (b - a) for x, (a, b) in zip(p.point, limits, strict=True)
        )

    n = config.population
    population = [evaluate(tuple(rng.random() for _ in limits)) for _ in range(n)]
    for _ in range(1, config.generations):
        ranks = [
            (i, -distance, s)
            for i, front in enumerate(fronts(population))
            for s, distance in zip(front, crowding(front), strict=True)
        ]

        def parent(group: list[tuple[int, float, Solution]] = ranks) -> Vector:
            return normalize(
                min(rng.choices(group, k=2), key=lambda entry: entry[:2])[2]
            )

        children = []
        for _j in range(n):
            a, b = parent(), parent()
            children.append(evaluate(_vary(a, b, rng)))
        pool = list(dict.fromkeys(population + children))
        population = []
        for front in fronts(pool):
            order = sorted(
                zip(crowding(front), front, strict=True), key=lambda pair: -pair[0]
            )
            population.extend(s for _, s in order[: n - len(population)])
            if len(population) == n:
                break
    return tuple(dict.fromkeys(fronts(population)[0]))


def _sbx(x: float, y: float, rng: Random) -> float:
    """Draw one bounded simulated binary crossover offspring, eta=15."""
    if abs(x - y) < 1e-14 or rng.random() < 0.5:
        return x
    lo, hi = sorted((x, y))
    lower = rng.random() < 0.5
    gap = hi - lo
    beta = 1 + 2 * (lo if lower else 1 - hi) / gap
    u = rng.random() * (2 - beta**-16)
    scale = (u if u <= 1 else 1 / (2 - u)) ** (1 / 16)
    return unit((lo + hi + (-gap if lower else gap) * scale) / 2)


def _mutate(x: float, rng: Random) -> float:
    """Bounded polynomial mutation, eta=20."""
    u = rng.random()
    if u < 0.5:
        return unit(x + (2 * u + (1 - 2 * u) * (1 - x) ** 21) ** (1 / 21) - 1)
    return unit(x + 1 - (2 * (1 - u) + (2 * u - 1) * x**21) ** (1 / 21))


def _vary(a: Vector, b: Vector, rng: Random) -> Vector:
    return tuple(
        _mutate(t, rng) if rng.random() < 1 / len(a) else t
        for t in (_sbx(x, y, rng) for x, y in zip(a, b, strict=True))
    )
