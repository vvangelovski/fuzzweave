"""Fixed-budget tests. Run from the project root."""

import json
import math
import random
import sys
import time
from statistics import median

import scipy
from scipy.optimize import differential_evolution

from fuzzweave import Search, minimize
from fuzzweave.strategies import optimize


def run():
    n = 5
    bounds = [(-5.0, 5.0)] * n
    for name, objective in [
        ("sphere", lambda x: sum((v - 0.37) ** 2 for v in x)),
        (
            "rosenbrock",
            lambda x: sum(
                100 * (x[i + 1] - x[i] ** 2) ** 2 + (1 - x[i]) ** 2
                for i in range(n - 1)
            ),
        ),
        (
            "rastrigin",
            lambda x: sum(v * v + 10 * (1 - math.cos(2 * math.pi * v)) for v in x),
        ),
    ]:
        for seed in range(40):
            cfg = Search(seed, 30, 60)
            algorithms = ["random", "legacy", "ep", "de", "cma", "scipy"]
            for method in algorithms[seed % 6 :] + algorithms[: seed % 6]:
                count = 0

                def loss(x, fn=objective):
                    nonlocal count
                    count += 1
                    return float(fn(x))

                start = time.perf_counter()
                if method == "scipy":
                    rng = random.Random(seed)
                    init = [[rng.uniform(a, b) for a, b in bounds] for _ in range(30)]
                    res = differential_evolution(
                        loss,
                        bounds,
                        maxiter=59,
                        init=init,
                        rng=seed,
                        polish=False,
                        atol=-1.0,
                        tol=0.0,
                    )
                    best = res.fun
                elif method == "legacy":
                    best = minimize(loss, bounds, config=cfg).loss
                else:
                    best = optimize(loss, bounds, config=cfg, method=method).loss
                if count != 1800:
                    raise AssertionError(count)
                yield {
                    "task": name,
                    "seed": seed,
                    "method": method,
                    "calls": count,
                    "loss": best,
                    "seconds": time.perf_counter() - start,
                    "scipy": scipy.__version__,
                    "python": sys.version.split()[0],
                }


if __name__ == "__main__":
    rows = list(run())
    print(json.dumps(rows))
    for task in sorted({r["task"] for r in rows}):
        for method in sorted({r["method"] for r in rows}):
            group = [r for r in rows if r["task"] == task and r["method"] == method]
            print(
                task,
                method,
                median(r["loss"] for r in group),
                median(r["seconds"] for r in group),
                file=sys.stderr,
            )
