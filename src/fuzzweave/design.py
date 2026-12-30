"""Finite-pool active experiments and surrogate-guided minimization."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import exp
from random import Random
from statistics import fmean, pvariance
from typing import Any

from .core import _number
from .search import Search, Vector
from .strategies import Bounds, box, optimize

type Function = Callable[[Vector], float]


def informative(points: Sequence[Vector], committee: Sequence[Function]) -> Vector:
    if not points or len(committee) < 2:
        raise ValueError("need points and two hypotheses")
    return max(points, key=lambda p: pvariance(_number(h(p)) for h in committee))


def d_optimal(
    features: Sequence[Vector], count: int, *, ridge: float = 1e-6
) -> tuple[int, ...]:
    import numpy as np

    x = np.asarray(features, dtype=float)
    if (
        x.ndim != 2
        or not x.shape[1]
        or not np.isfinite(x).all()
        or not 0 < count <= len(x)
        or _number(ridge) <= 0
    ):
        raise ValueError("invalid design")
    inv = np.eye(x.shape[1]) / ridge
    selected: list[int] = []
    for _ in range(count):
        gain = np.sum((x @ inv) * x, axis=1)
        gain[selected] = -np.inf
        i = int(np.argmax(gain))
        selected.append(i)
        v = inv @ x[i]
        inv -= np.outer(v, v) / (1 + gain[i])
    return tuple(selected)


@dataclass(frozen=True)
class Study:
    observed: tuple[tuple[Vector, float], ...]
    best_index: int
    validation: float


def experiment(
    pool: Sequence[Vector],
    committee: Sequence[Function],
    measure: Function,
    *,
    budget: int,
    holdout: Sequence[tuple[Vector, float]],
) -> Study:
    remaining = list(dict.fromkeys(pool))
    if (
        not 1 <= budget <= len(remaining)
        or not holdout
        or any(x in remaining for x, _ in holdout)
    ):
        raise ValueError("invalid budget or holdout")
    rows = []
    hypotheses = list(committee)
    for _ in range(budget):
        x = informative(remaining, hypotheses)
        remaining.remove(x)
        rows.append((x, _number(measure(x))))
        hypotheses.sort(key=lambda f: fmean((f(p) - y) ** 2 for p, y in rows))
        hypotheses = hypotheses[: max(2, len(hypotheses) - 1)]
    return Study(
        tuple(rows),
        list(committee).index(hypotheses[0]),
        fmean((_number(hypotheses[0](x)) - _number(y)) ** 2 for x, y in holdout),
    )


def surrogate(
    loss: Function, bounds: Bounds, *, budget: int, seed: int, exploration: float = 1.5
) -> tuple[tuple[Vector, float], ...]:
    import numpy as np

    limits = box(bounds)
    if budget < 3 or _number(exploration) < 0:
        raise ValueError("invalid budget or exploration")
    rng = Random(seed)

    def sample() -> Vector:
        return tuple(rng.uniform(a, b) for a, b in limits)

    def kernel(x: Vector, y: Vector) -> float:
        return exp(
            -sum(
                ((i - j) / (b - a)) ** 2
                for i, j, (a, b) in zip(x, y, limits, strict=True)
            )
            / 0.18
        )

    rows: list[tuple[Vector, float]] = []
    for i in range(budget):
        if i < 3:
            point = sample()
        else:
            points, ys = zip(*rows, strict=True)
            inv = np.linalg.inv(
                np.array([[kernel(x, y) for x in points] for y in points])
                + np.eye(i) * 1e-7
            )
            coef = inv @ (np.array(ys) - np.mean(ys))
            scale = exploration * max(float(np.std(ys)), 1e-6)

            def acquisition(
                x: Vector,
                pts: tuple[Vector, ...] = points,
                coef: np.ndarray[Any, Any] = coef,
                scale: float = scale,
                inv: np.ndarray[Any, Any] = inv,
            ) -> float:
                k = np.array([kernel(x, p) for p in pts])
                return float(k @ coef - scale * max(0.0, 1.0 - k @ inv @ k) ** 0.5)

            point = optimize(
                acquisition, limits, method="de", config=Search(seed + i, 12, 10)
            ).best
            if point in points:
                point = sample()
        rows.append((point, _number(loss(point))))
    return tuple(rows)


def invariants(
    fn: Function,
    points: Sequence[Vector],
    transforms: dict[str, Callable[[Vector], Vector]],
    *,
    tolerance: float = 1e-9,
) -> dict[str, Vector | None]:
    """Return first witnesses against proposed symmetries, or None when unrefuted."""
    if not points or _number(tolerance) < 0:
        raise ValueError("empty sample or invalid tolerance")
    return {
        k: next(
            (p for p in points if abs(_number(fn(p)) - _number(fn(t(p)))) > tolerance),
            None,
        )
        for k, t in transforms.items()
    }
