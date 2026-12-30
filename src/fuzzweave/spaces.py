"""Conditional unit-cube decoding and separable restart CMA."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import exp, hypot, log, sqrt
from random import Random
from statistics import median

from .core import _number
from .search import Result, Search, Vector
from .strategies import Bounds, box, project

type Settings = dict[str, float | int | str]


@dataclass(frozen=True)
class Parameter:
    name: str
    domain: tuple[float, float] | range | tuple[str, ...]
    when: tuple[str, str | int] | None = None


def decode(
    parameters: Sequence[Parameter],
    point: Vector,
    repair: Callable[[Settings], Settings] | None = None,
) -> Settings:
    out: Settings = {}
    names = set()
    for param, u in zip(parameters, point, strict=True):
        if param.name in names or not 0 <= _number(u) <= 1 or not param.domain:
            raise ValueError("invalid encoding")
        if param.when and param.when[0] not in names:
            raise ValueError("unknown condition")
        names.add(param.name)
        if param.when and out.get(param.when[0]) != param.when[1]:
            continue
        d = param.domain
        if isinstance(d, range) or isinstance(d[0], str):
            out[param.name] = d[min(int(u * len(d)), len(d) - 1)]
        else:
            a, b = map(float, d)
            out[param.name] = project((u,), box([(a, b)]))[0]
    return repair(out) if repair else out


def restart(
    loss: Callable[[Vector], float],
    bounds: Bounds,
    *,
    config: Search,
    mode: str = "ipop",
    repeats: int = 1,
    stagnation: int = 10,
) -> Result[Vector]:
    """Diagonal CMA with median repeats and increasing or alternating restart sizes."""
    limits = box(bounds)
    n = len(limits)
    if (
        mode not in ("ipop", "bipop")
        or repeats < 1
        or stagnation < 1
        or config.patience
        or config.population < 4
    ):
        raise ValueError("invalid restart options")
    budget = config.population * config.generations
    if budget % repeats:
        raise ValueError("repeats must divide call budget")
    rng = Random(config.seed)
    spent = run = 0
    hist = []
    best = float("inf")
    leader: Vector = ()
    while spent < budget:
        small = mode == "bipop" and run % 2
        size = config.population * 2 ** (run if mode == "ipop" else run // 2)
        if small:
            size = rng.randint(4, min(size, budget))
        sigma = 0.25 * (10 ** (-2 * rng.random()) if small else 1.0)
        mean = [rng.random() if run else 0.5 for _ in limits]
        var = [1.0] * n
        ps = [0.0] * n
        pc = [0.0] * n
        stale = 0
        local = float("inf")
        while spent < budget and stale < stagnation and sigma > 1e-12:
            batch = []
            for _ in range(min(size, (budget - spent) // repeats)):
                u = tuple(
                    1 - abs((m + sigma * sqrt(v) * rng.gauss(0, 1)) % 2 - 1)
                    for m, v in zip(mean, var, strict=True)
                )
                point = project(u, limits)
                score = median(_number(loss(point)) for _ in range(repeats))
                spent += repeats
                batch.append((score, u))
                if score < best:
                    best, leader = score, point
            hist.append(best)
            batch.sort()
            stale = stale + 1 if batch[0][0] >= local else 0
            local = min(local, batch[0][0])
            mu = max(1, len(batch) // 2)
            weights = [log((mu + 0.5) / (i + 1)) for i in range(mu)]
            total = sum(weights)
            weights = [w / total for w in weights]
            eff = 1 / sum(w * w for w in weights)
            cs = (eff + 2) / (n + eff + 5)
            cc = 4 / (n + 4)
            c1 = 1 / (n + 2)
            cm = min(0.5, eff / (n + eff))
            for j in range(n):
                steps = [(u[j] - mean[j]) / sigma for _, u in batch[:mu]]
                move = sum(w * x for w, x in zip(weights, steps, strict=True))
                mean[j] += sigma * move
                ps[j] = (1 - cs) * ps[j] + sqrt(cs * (2 - cs) * eff / var[j]) * move
                pc[j] = (1 - cc) * pc[j] + sqrt(cc * (2 - cc) * eff) * move
                moment = sum(w * x * x for w, x in zip(weights, steps, strict=True))
                var[j] = max(
                    1e-20, (1 - c1 - cm) * var[j] + c1 * pc[j] ** 2 + cm * moment
                )
            sigma = min(
                2.0, sigma * exp(min(1.0, cs / (1 + cs) * (hypot(*ps) / sqrt(n) - 1)))
            )
        run += 1
    return Result(leader, best, tuple(hist), spent, config)
