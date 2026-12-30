"""Compare equivalent clipped linear interpolation. Requires NumPy and SciPy."""

import json
import sys
from dataclasses import replace
from statistics import median
from time import perf_counter

import numpy as np
import scipy
from scipy.interpolate import RegularGridInterpolator

from examples.workers import TEMPLATE
from fuzzweave.batch import predict_many, prepare


def main():
    rng = np.random.default_rng(199)
    rows = rng.uniform([-10, -10], [140, 80], size=(100000, 2))
    python_rows = rows.tolist()
    models = [
        replace(TEMPLATE, values=tuple(rng.uniform(1.0, 12.0, 9))) for _ in range(16)
    ]
    grids = tuple(a.knots for a in TEMPLATE.axes)
    clipped = rows.clip([0.0, 0.0], [120.0, 60.0])

    def scipy_eval(m, x):
        return RegularGridInterpolator(grids, np.array(m.values).reshape(3, 3))(x)

    t = perf_counter()
    plan = prepare(TEMPLATE, rows)
    setup = perf_counter() - t
    methods = {
        "scalar": lambda m: np.array([m(*x) for x in python_rows]),
        "batch": lambda m: predict_many(m, rows),
        "scipy": lambda m: scipy_eval(m, rows.clip([0.0, 0.0], [120.0, 60.0])),
        "cached": plan,
        "scipy_preclipped": lambda m: scipy_eval(m, clipped),
    }
    times = {name: [] for name in methods}
    error = 0.0
    for i, model in enumerate(models):
        keys = list(methods)
        out = {}
        for name in keys[i % 5 :] + keys[: i % 5]:
            t = perf_counter()
            out[name] = methods[name](model)
            seconds = perf_counter() - t
            if i:
                times[name].append(seconds)
        for y in out.values():
            error = max(error, float(np.max(np.abs(out["scalar"] - y))))
            np.testing.assert_allclose(y, out["scalar"], rtol=1e-13, atol=1e-13)
    print(
        json.dumps(
            {
                "python": sys.version,
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "rows": len(rows),
                "setup_seconds": setup,
                "max_absolute_error": error,
                "median_seconds": {k: median(v) for k, v in times.items()},
                "raw": times,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
