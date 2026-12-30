"""Nguyen-1 and Nguyen-5 comparisons with disjoint test grids."""

import json
import math
from time import perf_counter

import numpy as np
from gplearn.genetic import SymbolicRegressor

from fuzzweave import Search
from fuzzweave.symbolic import discover


def run(task, seed, method):
    def f(x):
        if task == 1:
            return x + x * x + x**3
        return math.sin(x * x) * math.cos(x) - 1

    x = np.linspace(-1, 1, 21)
    y = np.asarray([f(z) for z in x])
    test = np.linspace(-1.5, 1.5, 300) + 0.00001
    truth = np.asarray([f(z) for z in test])
    t = perf_counter()
    if method == "gplearn":
        m = SymbolicRegressor(
            population_size=64,
            generations=40,
            tournament_size=6,
            stopping_criteria=-1.0,
            parsimony_coefficient=0.001,
            metric="mse",
            function_set=("add", "sub", "mul", "div", "sin", "cos"),
            random_state=seed,
        )
        m.fit(x[:, None], y)
        pred = m.predict(test[:, None])
        formula = str(m._program)
        calls = len(m.run_details_["generation"]) * 64
    else:
        r = discover(
            [{"x": float(z)} for z in x],
            tuple(map(float, y)),
            config=Search(seed, 64, 40),
            unary=("sin", "cos"),
        )
        pred = [r.best.predict({"x": float(z)}) for z in test]
        calls = r.evaluations
        formula = r.best.to_json()
    if calls != 2560:
        raise AssertionError(calls)
    return [
        task,
        seed,
        method,
        float(np.sqrt(np.mean((truth - pred) ** 2))),
        perf_counter() - t,
        formula,
    ]


if __name__ == "__main__":
    for seed in range(20):
        for k in (1, 5):
            for method in ("fw", "gplearn"):
                print(json.dumps(run(k, seed, method)), flush=True)
