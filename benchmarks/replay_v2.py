"""Run from a source tree with the evidence directory beside benchmarks."""

import json
import math
from pathlib import Path
from statistics import mean, median

from examples.workers import CONSTRAINTS, TEMPLATE, cost, feedback, workloads
from fuzzweave import Model, evaluate
from fuzzweave.audit import paired_interval
from fuzzweave.pareto import Solution, area
from fuzzweave.symbolic import Expr


def check(a, b):
    if not math.isclose(a, b, abs_tol=1e-12, rel_tol=1e-12):
        raise ValueError((a, b))


def main():
    root = Path("evidence")
    queue = [json.loads(s) for s in (root / "queue.jsonl").read_text().splitlines()]
    if [r["index"] for r in queue] != list(range(120)):
        raise ValueError("missing seeds")
    methods = ["deap", "legacy", "ep", "de", "cma"]
    for r in queue:
        test = workloads(6740000 + r["index"], 96)
        check(r["formula"], evaluate(feedback, test, cost).risk(0.4))
        for k in methods:
            m = CONSTRAINTS.apply(Model(TEMPLATE.axes, r[k]["vector"]))
            check(r[k]["risk"], evaluate(m, test, cost).risk(0.4))
            check(r[k]["calls"], 1024)
    print("Queue formula", mean(r["formula"] for r in queue))
    for k in methods:
        a = [r["deap"]["risk"] for r in queue]
        b = [r[k]["risk"] for r in queue]
        print(
            "Queue",
            k,
            mean(b),
            median(r[k]["seconds"] for r in queue),
            paired_interval(a, b, seed=22),
            sum(y < x for x, y in zip(a, b, strict=True)),
        )
    pairs = json.loads((root / "pareto.json").read_text())
    check(len(pairs), 80)
    for record in pairs:
        candidates = [
            Solution((x, y), (x * x + y * y, (1 - x) ** 2 + y * y))
            for x, y in record["points"]
        ]
        check(area(candidates, (1.1, 1.1)), record["area"])
        check(record["calls"], 1200)
    for k in ("deap", "fw"):
        print(
            "Pareto",
            k,
            *[
                median(r[name] for r in pairs if r["method"] == k)
                for name in ("area", "seconds")
            ],
        )
    data = json.loads((root / "discovery.json").read_text())
    check(len(data), 80)
    for r in data:
        tree = Expr.from_json(r["tree"])
        for split, xs in [
            ("train", range(-5, 6)),
            ("test", [i / 4 for i in range(-48, 49) if i % 4 or abs(i) > 20]),
        ]:
            check(
                r["max_" + split + "_error"],
                max(
                    abs(
                        tree.predict({"x": x})
                        - (x * x + 2 if r["task"] == "quadratic" else abs(x))
                    )
                    for x in xs
                ),
            )
    for task in ("absolute", "quadratic"):
        group = [r for r in data if r["task"] == task]
        print(
            "Programs",
            task,
            sum(r["max_train_error"] < 1e-10 for r in group),
            sum(r["max_test_error"] < 1e-10 for r in group),
            median(r["seconds"] for r in group),
        )
    cases = json.loads((root / "refine.json").read_text())
    check(len(cases), 40)
    for name, field in [
        ("before", "before_tree"),
        ("control", "control_tree"),
        ("after", "tree"),
    ]:
        for item in cases:
            expr = Expr.from_json(item[field])
            check(
                item[name],
                max(
                    abs(abs(x) - expr.predict({"x": x}))
                    for x in ((i + 0.13) / 11 for i in range(-132, 132))
                ),
            )
        print("Refinement", name, sum(r[name] < 1e-10 for r in cases))
    data = json.loads((root / "strategies.json").read_text())
    check(len(data), 720)
    for item in data:
        check(item["calls"], 1800)
    print(
        "Strategies checked budgets and counts only. Run benchmarks.strategies again to reproduce losses."
    )


if __name__ == "__main__":
    main()
