"""Offline matched-budget replay of v3 two-objective tasks."""

import json
from math import cos, dist, pi, sin, sqrt
from statistics import fmean

from fuzzweave import Search
from fuzzweave.pareto import area, nsga2


def wfg1(x):
    # WFG1, M=2, k=4. Normalize by the per-coordinate upper bounds.
    y = [v / (2 * i) for i, v in enumerate(x, 1)]
    for i in range(4, 10):
        t = abs(y[i] - 0.35) / (0.35 if y[i] <= 0.35 else 0.65)
        y[i] = (
            max(0.0, 0.8 - 0.8 * max(0.0, 0.75 - t) / 0.75)
            + max(0, t - 0.85) * 0.2 / 0.15
        )
    z = [v**0.02 for v in y]
    a = sum(i * z[i - 1] for i in range(1, 5)) / 10
    b = sum(i * z[i - 1] for i in range(5, 11)) / 45
    return b + 2 * (1 - cos(pi * a / 2)), b + 4 * (1 - a + sin(10 * pi * a) / (10 * pi))


def zdt1(x):
    g = 1 + 9 * sum(x[1:]) / len(x[1:])
    return x[0], g * (1 - sqrt(x[0] / g))


def convex(x):
    return x[0] ** 2 + x[1] ** 2, (1 - x[0]) ** 2 + x[1] ** 2


def run(task, seed):
    bounds = (
        [(0, 2 * i) for i in range(1, 11)]
        if task == wfg1
        else [(0, 1)] * (2 if task == convex else 10)
    )
    calls = 0

    def score(x):
        nonlocal calls
        calls += 1
        return task(x)

    pop = nsga2(score, bounds, config=Search(seed, 40, 30))
    assert calls == 1200
    if task == convex:
        return area(pop, (1.1, 1.1))
    grid = [i / 200 for i in range(201)]
    ref = (
        [(t, 1 - sqrt(t)) for t in grid]
        if task == zdt1
        else [
            wfg1([hi * (t if j < 4 else 0.35) for j, (_, hi) in enumerate(bounds)])
            for t in grid
        ]
    )
    return fmean(min(dist(r, p.losses) for p in pop) for r in ref)


def variation(sbx, poly):
    from fuzzweave.pareto import _mutate, _sbx, unit

    def vary(a, b, rng):
        child = []
        for x, y in zip(a, b, strict=True):
            if sbx:
                value = _sbx(x, y, rng)
            else:
                blend = rng.uniform(-0.2, 1.2)
                value = blend * x + (1 - blend) * y
            if rng.random() < 1 / len(a):
                value = _mutate(unit(value), rng) if poly else value + rng.gauss(0, 0.1)
            child.append(unit(value))
        return tuple(child)

    return vary


if __name__ == "__main__":
    from unittest.mock import patch

    from fuzzweave import pareto

    for name, operator in [
        ("blend", variation(False, False)),
        ("cross", variation(True, False)),
        ("mutation", variation(False, True)),
        ("final", pareto._vary),
    ]:
        with patch.object(pareto, "_vary", operator):
            for task in (zdt1, wfg1, convex):
                for seed in range(10):
                    print(
                        json.dumps([task.__name__, seed, run(task, seed), name, 1200]),
                        flush=True,
                    )
