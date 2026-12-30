"""Structural extrapolation test. Each seed sees the same exact samples."""

import json
import time

from fuzzweave import Search
from fuzzweave.symbolic import Expr, discover


def run(task, seed):
    xs = range(-5, 6)

    def f(x):
        return x * x + 2 if task == "quadratic" else abs(x)

    start = time.perf_counter()
    result = discover(
        [{"x": i} for i in xs], [f(i) for i in xs], config=Search(seed, 64, 50)
    )
    elapsed = time.perf_counter() - start
    best = Expr.from_json(result.best.to_json())
    points = [i / 4 for i in range(-48, 49) if i % 4 or abs(i) > 20]
    return {
        "seed": seed,
        "task": task,
        "tree": best.to_json(),
        "formula": best.simplify().formula(),
        "calls": result.evaluations,
        "max_train_error": max(abs(f(i) - best.predict({"x": i})) for i in xs),
        "max_test_error": max(abs(f(x) - best.predict({"x": x})) for x in points),
        "seconds": elapsed,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            [run(task, i) for task in ("quadratic", "absolute") for i in range(40)]
        )
    )
