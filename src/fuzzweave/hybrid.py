"""One-dimensional evolving fuzzy partitions and dense table diagnostics."""

from collections.abc import Sequence
from itertools import pairwise, product
from math import ceil
from random import Random
from statistics import fmean

from .core import Axis, Model, _number
from .search import Result, Search, Vector, evolve

type Data = Sequence[tuple[float, float]]


def table(xs: Vector, ys: Vector) -> Model:
    return Model((Axis("x", xs, tuple(f"p{i}" for i in range(len(xs)))),), ys)


def train(
    data: Data,
    validation: Data,
    *,
    config: Search,
    max_rules: int = 8,
    ridge: float = 0.0001,
    penalty: float = 0.001,
    epochs: int = 40,
    patience: int = 5,
) -> Result[Model]:
    """Evolve knot count, locations and outputs, then refine outputs by gradient descent."""
    xs = sorted({_number(x) for x, _ in data})
    if (
        len(xs) < 2
        or not validation
        or max_rules < 2
        or min(_number(ridge), _number(penalty)) < 0
        or min(epochs, patience) < 1
    ):
        raise ValueError("invalid data or settings")
    values = [_number(y) for _, y in data]

    def create(r: Random) -> Model:
        knots = tuple(
            sorted(
                [
                    xs[0],
                    xs[-1],
                    *r.sample(xs[1:-1], r.randint(0, min(max_rules, len(xs)) - 2)),
                ]
            )
        )
        return table(knots, tuple(r.choice(values) for _ in knots))

    def mutate(m: Model, r: Random) -> Model:
        knots = list(m.axes[0].knots)
        free = sorted(set(xs) - set(knots))
        if free and len(knots) < max_rules and r.random() < 0.5:
            knots.append(r.choice(free))
        elif len(knots) > 2:
            knots.pop(r.randrange(1, len(knots) - 1))
        knots.sort()
        return table(
            tuple(knots),
            tuple(m(x) + r.gauss(0, 0.1) * (max(values) - min(values)) for x in knots),
        )

    def refine(m: Model) -> tuple[float, Model]:
        axis = m.axes[0]
        design = [(*axis._cell(x), y) for x, y in data]
        best = float("inf")
        chosen = m
        stale = 0
        for _ in range(epochs):
            score = fmean(
                (m(x) - _number(y)) ** 2 for x, y in validation
            ) + penalty * len(m.values)
            if score < best:
                best, chosen, stale = score, m, 0
            else:
                stale += 1
                if stale >= patience:
                    break
            gradient = [ridge * v for v in m.values]
            for i, t, y in design:
                err = ((1 - t) * m.values[i] + t * m.values[i + 1] - y) / len(data)
                gradient[i] += (1 - t) * err
                gradient[i + 1] += t * err
            m = Model(
                m.axes,
                tuple(
                    v - g / (1 + ridge) for v, g in zip(m.values, gradient, strict=True)
                ),
            )
        return best, chosen

    result = evolve(lambda m: refine(m)[0], create=create, mutate=mutate, config=config)
    return Result(
        refine(result.best)[1], result.loss, result.history, result.evaluations, config
    )


def reduce_type2(rules: Sequence[tuple[float, float, float]]) -> tuple[float, float]:
    """Exact extrema of a weighted mean over independent firing intervals."""
    rows = sorted(tuple(map(_number, r)) for r in rules)
    if (
        not rows
        or any(not 0 <= l <= h <= 1 for _, l, h in rows)
        or not any(h for _, _, h in rows)
    ):
        raise ValueError("invalid firing intervals")
    means = []
    for k in range(len(rows) + 1):
        for reverse in (True, False):
            weights = [
                h if (i < k) == reverse else l for i, (_, l, h) in enumerate(rows)
            ]
            if sum(weights):
                means.append(
                    sum(w * r[0] for w, r in zip(weights, rows, strict=True))
                    / sum(weights)
                )
    return min(means), max(means)


def envelope(model: Model, row: Sequence[float | None]) -> tuple[float, float]:
    """Exact output range for missing coordinates by multilinear interpolation."""
    grid = [
        a.knots if x is None else (_number(x),)
        for a, x in zip(model.axes, row, strict=True)
    ]
    ys = [model(*p) for p in product(*grid)]
    return min(ys), max(ys)


def calibrate(errors: Vector, alpha: float) -> float:
    """Split conformal radius from held-out absolute residuals."""
    if not 0 < alpha < 1:
        raise ValueError("invalid alpha")
    k = ceil((len(errors) + 1) * (1 - alpha))
    return (
        sorted(abs(_number(e)) for e in errors)[k - 1]
        if k <= len(errors)
        else float("inf")
    )


def audit(model: Model, samples: Sequence[Vector]) -> dict[str, object]:
    values = [model(*x) for x in samples]
    return {
        "guaranteed_range": (min(model.values), max(model.values)),
        "guaranteed_nondecreasing": tuple(
            a.name for a in model.axes if model.monotone(a.name)
        ),
        "sampled_range": (min(values), max(values)) if values else None,
    }


def counterfactual(model: Model, row: Vector, target: float) -> Vector | None:
    """Closest single-coordinate change reaching at least target in physical units."""
    if model(*row) >= _number(target):
        return row
    candidates = []
    for i, axis in enumerate(model.axes):
        for x, y in pairwise(axis.knots):
            left = row[:i] + (x,) + row[i + 1 :]
            right = row[:i] + (y,) + row[i + 1 :]
            a, b = model(*left), model(*right)
            if min(a, b) <= target <= max(a, b) and a != b:
                v = x + (target - a) * (y - x) / (b - a)
                candidates.append((abs(v - row[i]), row[:i] + (v,) + row[i + 1 :]))
    return min(candidates)[1] if candidates else None
