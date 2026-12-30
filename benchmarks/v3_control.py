"""Plant cross-check and optimizer matched budget experiment."""

import json
from dataclasses import asdict
from time import perf_counter

import control
import numpy as np
from scipy.optimize import differential_evolution

from fuzzweave import Axis, Model, Search
from fuzzweave.control import PID, Scenario, plant, scenarios_score, simulate, tune


def trial(seed):
    cases = {
        "normal": (plant("thermal"), Scenario(steps=80)),
        "noisy": (
            plant("thermal", 0.85),
            Scenario(steps=80, noise=0.03, delay=2, seed=seed),
        ),
    }
    test = {
        str(i): (
            plant("thermal", g),
            Scenario(
                noise=0.05, delay=d, disturbance=-0.15, seed=10000 + seed * 100 + i
            ),
        )
        for i, (d, g) in enumerate([(1, 0.85), (3, 1.0), (5, 1.15)])
    }
    grid = Model(
        tuple(
            Axis(k, (-1, 0, 1), ("negative", "zero", "positive")) for k in ("e", "d")
        ),
        (0.0,) * 9,
    )
    for name in ("fixed", "pid", "hybrid", "fuzzy", "scipy"):
        t = perf_counter()
        if name == "fixed":
            p = PID(2.0, 1.0, 0.0)
            calls = 0
        elif name == "scipy":

            def loss(x, training=cases):
                return max(v.loss for v in scenarios_score(PID(*x), training).values())

            r = differential_evolution(
                loss,
                [(0.0, 8.0), (0.0, 4.0), (0.0, 2.0)],
                popsize=6,
                maxiter=15,
                tol=0.0,
                atol=-1.0,
                rng=seed,
                polish=False,
            )
            p = PID(*map(float, r.x))
            calls = r.nfev
        else:
            p, result = tune(
                cases,
                Search(seed, 18, 16),
                correction=grid if name != "pid" else None,
                fuzzy_only=name == "fuzzy",
            )
            calls = result.evaluations
        elapsed = perf_counter() - t
        if calls != (0 if name == "fixed" else 288):
            raise AssertionError(calls)
        yield {
            "method": name,
            "seed": seed,
            "calls": int(calls),
            "seconds": elapsed,
            "params": asdict(p),
            "held_out": [v.loss for v in scenarios_score(p, test).values()],
        }


if __name__ == "__main__":
    s = Scenario(limit=1.0)
    y = simulate(plant("thermal"), lambda e, i, d: 1.0, s).outputs
    _, expected = control.step_response(
        control.tf([1], [2, 1]), np.arange(s.steps + 1) * s.dt
    )
    print(json.dumps({"step_max_error": float(max(abs(expected[1:] - y)))}), flush=True)
    for seed in range(20):
        for row in trial(seed):
            print(json.dumps(row), flush=True)
