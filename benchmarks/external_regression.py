"""One local numeric Feynman or SRBench CSV per invocation, target last."""

import argparse
import csv
import json
from pathlib import Path
from random import Random
from statistics import fmean
from time import perf_counter

from fuzzweave import Search
from fuzzweave.discovery import lexicase
from fuzzweave.symbolic import Expr


def compare(path, method, seed):
    with path.open(newline="") as stream:
        reader = csv.reader(stream)
        *names, target = next(reader)
        samples = [tuple(map(float, row)) for row in reader]
    if (
        len(samples) < 5
        or not names
        or len(set(names + [target])) != len(names) + 1
        or any(len(r) != len(names) + 1 for r in samples)
    ):
        raise ValueError("need numeric rectangular CSV with unique headers")
    Random(seed).shuffle(samples)
    cut = 4 * len(samples) // 5
    train, test = samples[:cut], samples[cut:]
    y = tuple(r[-1] for r in train)
    start = perf_counter()
    if method == "fw":
        variables = [Expr("var", value=k) for k in names]
        pool = [
            *variables,
            Expr("const", value=1.0),
            *(Expr(op, (x,)) for x in variables for op in ("sin", "cos")),
        ]

        def row(r):
            return dict(zip(names, r[:-1], strict=True))

        fit = lexicase(
            pool, list(map(row, train)), y, affine=True, config=Search(seed, 64, 40)
        )
        pred = [fit.best.predict(row(r)) for r in test]
        formula = fit.best.to_json()
    else:
        import numpy as np

        if method == "gplearn":
            from gplearn.genetic import SymbolicRegressor

            model = SymbolicRegressor(
                population_size=64,
                generations=40,
                random_state=seed,
                metric="mse",
                stopping_criteria=-1.0,
                function_set=("add", "sub", "mul", "div", "sin", "cos"),
            )
        else:
            from pysr import PySRRegressor

            model = PySRRegressor(
                max_evals=2560,
                parallelism="serial",
                deterministic=True,
                random_state=seed,
                binary_operators=["+", "-", "*", "/"],
                unary_operators=["sin", "cos"],
                progress=False,
                verbosity=0,
            )
        model.fit(np.asarray(train)[:, :-1], np.asarray(y))
        pred = model.predict(np.asarray(test)[:, :-1])
        formula = str(model)
    return {
        "dataset": path.name,
        "seed": seed,
        "method": method,
        "target": target,
        "train": cut,
        "test": len(test),
        "mse": fmean((float(v) - r[-1]) ** 2 for v, r in zip(pred, test, strict=True)),
        "seconds": perf_counter() - start,
        "formula": formula,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--method", choices=["fw", "gplearn", "pysr"], default="fw")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(compare(args.csv, args.method, args.seed), allow_nan=False))
