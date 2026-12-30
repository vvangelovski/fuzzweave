"""Offline time splits, scalar ODE validation and symbolic holdouts."""

import json
from math import cos, exp, sin
from pathlib import Path
from statistics import fmean

from fuzzweave import Search
from fuzzweave.discovery import lexicase, trajectory
from fuzzweave.labs import chronological
from fuzzweave.symbolic import Expr


def timing(path):
    rows = list(map(json.loads, path.read_text().splitlines()))
    results = {}
    for method in sorted({r[2] for r in rows}):
        values = tuple(r[4] for r in rows if r[2] == method)
        a, b, shift = chronological(values, int(0.8 * len(values)))
        results[method] = {
            "train": len(a),
            "test": len(b),
            "shift_seconds": shift,
            "holdout_mae_seconds": fmean(abs(v - fmean(a)) for v in b),
        }
    return results


def ode(external=False):
    dt = 0.05
    series = tuple(exp(-0.8 * i * dt) for i in range(61))
    test = tuple(2 * exp(-0.8 * i * dt) for i in range(61))
    data = [
        (series[i], (series[i + 1] - series[i - 1]) / (2 * dt)) for i in range(1, 60)
    ]
    x = Expr("var", value="x")
    fit = lexicase(
        [x, Expr("mul", (Expr("const", value=-1.0), x)), Expr("mul", (x, x))],
        [{"x": v} for v, _ in data],
        tuple(y for _, y in data),
        config=Search(0, 24, 30),
    )
    result = {"rate": fit.best.to_json(), "test_mse": trajectory(fit.best, test, dt)}
    if external:
        import numpy as np
        import pysindy as ps

        from fuzzweave.control import Plant

        m = ps.SINDy(feature_library=ps.PolynomialLibrary(degree=2))
        m.fit(np.asarray(series)[:, None], t=dt)
        system = Plant(
            (test[0],), lambda state, u: (float(m.predict(np.asarray([state]))[0, 0]),)
        )
        state = system.initial
        errors = []
        for v in test[1:]:
            state = system.step(state, 0, dt)
            errors.append((state[0] - v) ** 2)
        result["pysindy_mse"] = fmean(errors)
    return result


def symbolic(task, seed):
    f = {
        "nguyen1": lambda x: x + x * x + x**3,
        "nguyen5": lambda x: sin(x * x) * cos(x) - 1,
    }[task]
    grid = [i / 10 for i in range(-10, 11)]
    x = Expr("var", value="x")
    pool = [
        x,
        Expr("const", value=1.0),
        Expr("sin", (x,)),
        Expr("cos", (x,)),
        *(Expr(op, (x, x)) for op in ("add", "mul", "sub", "div")),
    ]
    fit = lexicase(
        pool,
        [{"x": v} for v in grid],
        tuple(map(f, grid)),
        affine=True,
        config=Search(seed, 64, 40),
    )
    test = [-1.5 + 3 * i / 299 + 0.00001 for i in range(300)]
    return [
        task,
        seed,
        fit.evaluations,
        fmean((fit.best.predict({"x": v}) - f(v)) ** 2 for v in test),
        fit.best.to_json(),
    ]


if __name__ == "__main__":
    import sys

    print(
        json.dumps(
            {
                "timings": timing(Path("proof/mac/scalar.jsonl")),
                "ode": ode("--pysindy" in sys.argv),
                "symbolic": [
                    symbolic(task, i)
                    for task in ("nguyen1", "nguyen5")
                    for i in range(10)
                ],
            },
            indent=2,
        )
    )
