"""Rescore archived controllers without refitting. Requires only Fuzzweave."""

import argparse
import json
from math import isclose
from pathlib import Path

from examples.irrigation import Feedback
from examples.weather import score
from examples.workers import CONSTRAINTS, TEMPLATE, cost, feedback, workloads
from fuzzweave import Model, evaluate

from .stress import worlds


def check(a, b):
    if not isclose(a, b, rel_tol=1e-12, abs_tol=1e-13):
        raise AssertionError((a, b))


def replay(row):
    i = row["index"]
    checks = 0
    if "deap" in row:
        cases = workloads(5600000 + i, 96)
        for name, item in row["results"].items():
            if name == "hand":
                model = TEMPLATE
            elif name == "formula":
                model = feedback
            else:
                model = Model.from_json(json.dumps(item["model"]))
                CONSTRAINTS.check(model)
            rpt = evaluate(model, cases, cost)
            check(rpt.risk(0.4), item["risk"])
            checks += 1
            for k, v in rpt.losses:
                check(v, item["losses"][k])
                checks += 1
    else:
        _, _, cases = worlds(i, row["train_cases"])
        for name, item in row["results"].items():
            model = (
                Feedback(**item["model"])
                if name.startswith("feedback")
                else Model.from_json(json.dumps(item["model"]))
            )
            for k, data in cases.items():
                for actual, expected in zip(
                    score(model, data), item["scores"][k], strict=True
                ):
                    check(actual, expected)
                    checks += 1
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int)
    a = parser.parse_args()
    with a.path.open() as f:
        counts = [
            replay(json.loads(line))
            for i, line in enumerate(f)
            if i >= a.start and (a.stop is None or i < a.stop)
        ]
    print(a.path.name, len(counts), "records", sum(counts), "matching scalar metrics")
