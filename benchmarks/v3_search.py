"""Equal objective-call studies of optimization strategies and competing solvers."""

import json
import math
import random
import time

import cma
import numpy as np
from pymoo.algorithms.moo.moead import MOEAD
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.indicators.igd import IGD
from pymoo.optimize import minimize
from pymoo.problems import get_problem
from scipy.optimize import differential_evolution

from fuzzweave import Search
from fuzzweave.adaptive import adaptive
from fuzzweave.many import directions, many


def scalar(method, task, seed):
    n = 5
    calls = 0

    def loss(x):
        nonlocal calls
        calls += 1
        if task == "sphere":
            return float(sum((v - 0.37) ** 2 for v in x))
        if task == "rosenbrock":
            return float(
                sum(
                    100 * (x[i + 1] - x[i] ** 2) ** 2 + (1 - x[i]) ** 2
                    for i in range(n - 1)
                )
            )
        if task == "ackley":
            return (
                20
                + math.e
                - 20 * math.exp(-0.2 * math.sqrt(sum(v * v for v in x) / n))
                - math.exp(sum(math.cos(2 * math.pi * v) for v in x) / n)
            )
        return float(sum(v * v + 10 * (1 - math.cos(2 * math.pi * v)) for v in x))

    bounds = [(-5.0, 5.0)] * n
    t = time.perf_counter()
    if method == "scipy":
        rng = random.Random(seed)
        init = [[rng.uniform(a, b) for a, b in bounds] for _ in range(30)]
        best = differential_evolution(
            loss, bounds, init=init, rng=seed, maxiter=59, polish=False, atol=-1, tol=0
        ).fun
    elif method == "pycma":
        es = cma.CMAEvolutionStrategy(
            [0.0] * n,
            2.5,
            {"bounds": [-5.0, 5.0], "verbose": -9, "popsize": 30, "seed": seed + 1},
        )
        for _ in range(60):
            xs = es.ask()
            es.tell(xs, [loss(x) for x in xs])
        best = es.best.f
    else:
        best = adaptive(loss, bounds, method=method, config=Search(seed, 30, 60)).loss
    if calls != 1800:
        raise AssertionError(calls)
    return [task, seed, method, float(best), time.perf_counter() - t, calls]


def multi(method, task, seed):
    refs = directions(3, 6)
    rng = np.random.default_rng(99)
    if task == "dtlz2":
        pf = rng.uniform(size=(1500, 3))
        pf = pf / np.linalg.norm(pf, axis=1)[:, None]
    else:
        pf = rng.dirichlet(np.ones(3), size=1500) * 0.5
    p = get_problem(task, n_var=7, n_obj=3)
    t = time.perf_counter()
    if method.startswith("pymoo"):
        algo = (
            MOEAD(ref_dirs=np.array(refs), n_neighbors=6)
            if method.endswith("moead")
            else NSGA3(ref_dirs=np.array(refs))
        )
        result = minimize(p, algo, ("n_gen", 40), seed=seed)
        losses = result.F
        calls = result.algorithm.evaluator.n_eval
    else:
        calls = 0

        def obj(x):
            nonlocal calls
            calls += 1
            return tuple(map(float, p.evaluate(np.array(x))))

        pop = many(
            obj,
            [(0.0, 1.0)] * 7,
            method=method,
            references=refs,
            config=Search(seed, len(refs), 40),
        )
        losses = np.array([r.losses for r in pop])
    elapsed = time.perf_counter() - t
    if calls != 1120:
        raise AssertionError(calls)
    return [task, seed, method, float(IGD(pf)(losses)), elapsed, int(calls)]


if __name__ == "__main__":
    for seed in range(20):
        for task in ["sphere", "rosenbrock", "ackley", "rastrigin"]:
            for m in ("jade", "shade", "active", "portfolio", "scipy", "pycma"):
                print(json.dumps(scalar(m, task, seed)), flush=True)
        for task in ["dtlz1", "dtlz2"]:
            for m in ("nsga3", "moead", "pymoo-nsga3", "pymoo-moead"):
                print(json.dumps(multi(m, task, seed)), flush=True)
