"""Box-constrained population strategies. Generation order determines ties."""

from collections.abc import Callable, Iterable
from concurrent.futures import Executor
from math import exp, sqrt
from random import Random
from typing import Literal

from .core import _number
from .search import Result, Search, Vector

type Bounds = Iterable[tuple[float, float]]
type Method = Literal["ep", "de", "cma", "random"]


def box(bounds: Bounds) -> tuple[tuple[float, float], ...]:
    limits = tuple((_number(a), _number(b)) for a, b in bounds)
    if not limits or any(_number(b - a) <= 0 for a, b in limits):
        raise ValueError("need finite positive widths")
    return limits


def unit(x: float) -> float:
    return min(1.0, max(0.0, x))


def project(u: Vector, limits: tuple[tuple[float, float], ...]) -> Vector:
    return tuple(
        min(b, max(a, a + x * (b - a))) for x, (a, b) in zip(u, limits, strict=True)
    )


def optimize(
    loss: Callable[[Vector], float],
    bounds: Bounds,
    *,
    method: Method,
    config: Search,
    executor: Executor | None = None,
) -> Result[Vector]:
    limits = box(bounds)
    n = len(limits)
    size = config.population
    if size < 4 or method not in ("ep", "de", "random", "cma"):
        raise ValueError("unknown strategy or population below four")
    rng = Random(config.seed)

    def fresh() -> Vector:
        return tuple(rng.random() for _ in limits)

    pop = [fresh() for _ in range(size)]
    scales = [(0.15,) * n] * size
    values: list[float] = []
    hist: list[float] = []
    best = float("inf")
    winner: Vector = ()
    stale = 0
    if method == "cma":
        from .covariance import CMA

        state = CMA(n, size)
    for generation in range(config.generations):
        if method == "cma":
            trial = state.ask(rng)
        elif not generation or method == "random":
            trial = pop if not generation else [fresh() for _ in pop]
        elif method == "de":
            trial = []
            for i, parent in enumerate(pop):
                ids = rng.sample(range(size - 1), 3)
                a, b, c = [pop[j + (j >= i)] for j in ids]
                force = rng.randrange(n)
                trial.append(
                    tuple(
                        unit(a[k] + 0.7 * (b[k] - c[k]))
                        if k == force or rng.random() < 0.85
                        else parent[k]
                        for k in range(n)
                    )
                )
        else:
            trial = []
            steps = []
            for parent, s in zip(pop, scales, strict=True):
                common = rng.gauss(0, 1) / sqrt(2 * n)
                step = tuple(
                    max(
                        1e-9,
                        min(0.5, v * exp(common + rng.gauss(0, 1) / sqrt(2 * sqrt(n)))),
                    )
                    for v in s
                )
                steps.append(step)
                trial.append(
                    tuple(
                        unit(x + rng.gauss(0, v))
                        for x, v in zip(parent, step, strict=True)
                    )
                )
        points = [project(x, limits) for x in trial]
        scores = list(
            map(
                _number,
                map(loss, points) if executor is None else executor.map(loss, points),
            )
        )
        idx = min(range(size), key=scores.__getitem__)
        if scores[idx] < best:
            best, winner, stale = scores[idx], points[idx], 0
        else:
            stale += 1
        hist.append(best)
        if config.patience and stale >= config.patience:
            break
        if method == "cma":
            state.tell(trial, scores)
        elif method == "ep" and generation:
            pool = list(zip(values + scores, pop + trial, scales + steps, strict=True))

            # Pairwise stochastic ranking preserves several competing lineages.
            def key(
                item: tuple[float, Vector, Vector],
                group: list[tuple[float, Vector, Vector]] = pool,
            ) -> tuple[int, float]:
                return sum(item[0] > rng.choice(group)[0] for _ in range(10)), item[0]

            selected = sorted(pool, key=key)[:size]
            values = [r[0] for r in selected]
            pop = [r[1] for r in selected]
            scales = [r[2] for r in selected]
        elif method == "de" and generation:
            for i, v in enumerate(scores):
                if v <= values[i]:
                    pop[i], values[i] = trial[i], v
        else:
            values = scores
    return Result(winner, best, tuple(hist), size * len(hist), config)
