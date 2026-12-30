"""Selected shifted functions and fronts. No claim of full suite coverage."""

import json
from time import perf_counter

import ioh
import numpy as np
from opfunu.cec_based.cec2017 import F12017
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.indicators.igd import IGD
from pymoo.optimize import minimize
from pymoo.problems import get_problem
from scipy.optimize import differential_evolution

from fuzzweave import Search
from fuzzweave.adaptive import adaptive
from fuzzweave.pareto import nsga2


def compare(task, seed, method):
    calls = 0

    def score(x):
        nonlocal calls
        calls += 1
        return float(f(np.array(x)) - target)

    if task.startswith("bbob"):
        f = ioh.get_problem(int(task[4:]), instance=1, dimension=10)
        target = f.optimum.y
        bounds = [(-5.0, 5.0)] * 10
    else:
        q = F12017(ndim=10)
        f = q.evaluate
        target = q.f_global
        bounds = [(-100.0, 100.0)] * 10
    start = perf_counter()
    if method == "scipy":
        value = differential_evolution(
            score, bounds, rng=seed, maxiter=59, popsize=3, polish=False, atol=-1, tol=0
        ).fun
    else:
        value = adaptive(score, bounds, method=method, config=Search(seed, 30, 60)).loss
    assert calls == 1800
    return [task, seed, method, float(value), perf_counter() - start, calls]


def front(task, seed, method):
    p = get_problem(task, n_var=10, **({"k": 4, "n_obj": 2} if task == "wfg1" else {}))
    grid = np.linspace(0, 1, 201)
    if task == "zdt1":
        ref = np.column_stack((grid, 1 - np.sqrt(grid)))
    else:
        # Evaluate the known distance optimum along the position coordinate.
        samples = np.full((201, 10), 0.35)
        samples[:, :4] = grid[:, None]
        ref = p.evaluate(samples * p.xu)
    calls = 0

    def loss(x):
        nonlocal calls
        calls += 1
        return tuple(map(float, p.evaluate(np.asarray(x))))

    start = perf_counter()
    if method == "pymoo":
        res = minimize(p, NSGA2(pop_size=40), ("n_gen", 30), seed=seed)
        calls = res.algorithm.evaluator.n_eval
        scores = res.F
    else:
        out = nsga2(
            loss,
            list(zip(p.xl.tolist(), p.xu.tolist(), strict=True)),
            config=Search(seed, 40, 30),
        )
        scores = np.array([s.losses for s in out])
    elapsed = perf_counter() - start
    assert calls == 1200
    return [task, seed, method, float(IGD(ref)(scores)), elapsed, int(calls)]


if __name__ == "__main__":
    for i in range(10):
        for task in ("bbob1", "bbob15", "cec17f1"):
            for m in ("active", "shade", "lshade", "jso", "de_portfolio", "scipy"):
                print(json.dumps(compare(task, i, m)), flush=True)
        for task in ("zdt1", "wfg1"):
            for m in ("fw", "pymoo"):
                print(json.dumps(front(task, i, m)), flush=True)
