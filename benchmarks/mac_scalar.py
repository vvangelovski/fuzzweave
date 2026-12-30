"""Short-budget selection study. All initial samples and exploration are charged."""

import itertools
import json
from math import cos, pi
from time import perf_counter

from fuzzweave import Search
from fuzzweave.adaptive import adaptive


def trial(seed, task, method):
    calls = 0
    trace = []

    def loss(x):
        nonlocal calls
        calls += 1
        y = [v - 0.31 for v in x]
        if task == "sphere":
            return sum(v * v for v in y)
        if task == "ellipsoid":
            return sum(10**i * v * v for i, v in enumerate(y))
        if task == "rastrigin":
            return sum(v * v + 10 * (1 - cos(2 * pi * v)) for v in y)
        return sum(
            100 * (b - a * a) ** 2 + (1 - a) ** 2 for a, b in itertools.pairwise(y)
        )

    start = perf_counter()
    out = adaptive(
        loss, [(-5.0, 5.0)] * 5, method=method, config=Search(seed, 16, 20), trace=trace
    )
    assert calls == out.evaluations == 320
    return [
        task,
        seed,
        method,
        out.loss,
        perf_counter() - start,
        calls,
        trace.count("jade"),
        trace.count("shade"),
    ]


if __name__ == "__main__":
    for seed in range(500):
        for task in ("sphere", "ellipsoid", "rastrigin", "rosenbrock"):
            for method in ("jade", "shade", "lshade", "jso", "de_portfolio"):
                print(json.dumps(trial(seed, task, method)), flush=True)
