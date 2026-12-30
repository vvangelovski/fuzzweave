"""Two-by-two ablation per policy family on previously unused weather seeds."""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

from examples.irrigation import train
from examples.weather import scenarios, score
from fuzzweave import Model, Search


def fault(cases, fn):
    return [
        (m, e, [(fn(j, r), noise, net) for j, (r, noise, net) in enumerate(series)])
        for m, e, series in cases
    ]


def worlds(i, n):
    train_set = scenarios(4000000 + i, n // 2) + scenarios(4100000 + i, n // 2, True)
    augmented = train_set.copy()
    for j in (0, n // 2):
        augmented[j : j + 1] = fault(train_set[j : j + 1], lambda day, r: 1.0)
        augmented[j + 1 : j + 2] = fault(train_set[j + 1 : j + 2], lambda day, r: 1 - r)
    nominal = scenarios(4200000 + i, 64)
    shifted = scenarios(4300000 + i, 64, True)
    tests = {
        "regular": nominal,
        "shift": shifted,
        "high": fault(nominal, lambda day, r: 1.0),
        "inverted": fault(nominal, lambda day, r: 1 - r),
        "low": fault(nominal, lambda day, r: 0.0),
        "burst": fault(shifted, lambda day, r: 1.0 if 20 <= day < 34 else r),
        "lag": [
            (
                m,
                e,
                [
                    (series[max(0, j - 3)][0], b, q)
                    for j, (_, b, q) in enumerate(series)
                ],
            )
            for m, e, series in shifted
        ],
    }
    return train_set, augmented, tests


def trial(i, n, pop, rounds):
    original, augmented, tests = worlds(i, n)
    config = Search(
        seed=4400000 + i,
        population=pop,
        generations=rounds,
        survivors=pop // 4,
        immigrants=pop // 10,
    )
    results = {}
    for family in ("feedback", "fuzzy"):
        for label, data, cap in [
            ("base", original, None),
            ("cap", original, 0.25),
            ("fault", augmented, None),
            ("both", augmented, 0.25),
        ]:
            model, result = train(data, config, family, cap)
            if isinstance(model, Model):
                if not model.monotone(
                    "forecast", increasing=False
                ) or not model.monotone("moisture", increasing=False):
                    raise AssertionError(model)
                if cap is not None and model.influence("forecast") > cap + 1e-14:
                    raise AssertionError(model)
                if model != Model.from_json(model.to_json()):
                    raise AssertionError(model)
            results[family + "_" + label] = {
                "model": json.loads(model.to_json())
                if isinstance(model, Model)
                else asdict(model),
                "history": result.history,
                "scores": {k: score(model, s) for k, s in tests.items()},
            }
    return {"index": i, "train_cases": n, "config": asdict(config), "results": results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    for k, v in [
        ("trials", 4),
        ("workers", 1),
        ("cases", 24),
        ("population", 32),
        ("rounds", 48),
        ("seconds", 0),
        ("start", 0),
    ]:
        parser.add_argument("--" + k, default=v, type=int)
    a = parser.parse_args()
    if a.cases < 8 or a.cases % 2 or a.start < 0 or a.start + a.trials > 100000:
        parser.error("invalid trial range or case count")
    start = time.monotonic()
    with open(a.path, "x") as f, ThreadPoolExecutor(a.workers) as pool:
        for first in range(a.start, a.start + a.trials, a.workers):
            if a.seconds and time.monotonic() - start >= a.seconds:
                break
            indices = range(first, min(first + a.workers, a.start + a.trials))
            for row in pool.map(
                lambda i: trial(i, a.cases, a.population, a.rounds), indices
            ):
                row.update(
                    version=sys.version.split()[0],
                    gil=sys._is_gil_enabled(),
                    elapsed=time.monotonic() - start,
                )
                print(json.dumps(row), file=f, flush=True)
                print(row["index"], row["elapsed"], flush=True)


if __name__ == "__main__":
    main()
