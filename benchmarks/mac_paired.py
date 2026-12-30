"""Paired constrained convex and DTLZ2 trials."""

import json
from math import cos, dist, pi, sin
from statistics import fmean

from fuzzweave import Search
from fuzzweave.many import directions, many
from fuzzweave.pareto import area, nsga2

from .mac_fronts import convex


def trial(task, seed, method):
    calls = 0

    def score(x):
        nonlocal calls
        calls += 1
        if task == "constrained":
            return convex(x)
        r = 1 + sum((v - 0.5) ** 2 for v in x[1:])
        return r * cos(pi * x[0] / 2), r * sin(pi * x[0] / 2)

    config = Search(seed, 40, 30)
    if task == "constrained":
        out = nsga2(
            score,
            [(0, 1)] * 2,
            config=config,
            constraints=[lambda x: 0.25 - x[0], lambda x: x[0] - 0.75],
        )
        assert all(p.violation == 0 for p in out)
        value = area(out, (1.1, 1.1))
    else:
        if method == "nsga2":
            out = nsga2(score, [(0, 1)] * 11, config=config)
        else:
            out = many(
                score,
                [(0, 1)] * 11,
                config=config,
                references=directions(2, 39),
                method=method,
            )
        value = fmean(
            min(dist((cos(i * pi / 400), sin(i * pi / 400)), p.losses) for p in out)
            for i in range(201)
        )
    assert calls == 1200
    return [task, seed, method, value, calls]


if __name__ == "__main__":
    for seed in range(10):
        for method in ("nsga2", "nsga3", "moead"):
            print(json.dumps(trial("dtlz2", seed, method)))
        print(json.dumps(trial("constrained", seed, "nsga2")))
