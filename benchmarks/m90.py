"""Verify the M90 Mac records and produce paired, common-unit comparisons."""

import json
from math import isfinite, sqrt
from pathlib import Path
from statistics import median

from .mac_verify import verify


def check(root: Path):
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    verify(root.parent)

    def rows(name):
        return [json.loads(line) for line in (root / name).read_text().splitlines()]

    for label, gil in [("standard", True), ("free", False)]:
        report = (root / f"{label}.txt").read_text().splitlines()
        assert report[0].endswith(str(gil)) and report[-1] == "OK"
        totals = json.loads((root / f"{label}.json").read_text())["totals"]
        statements = totals["covered_lines"] / totals["num_statements"]
        branches = totals["covered_branches"] / totals["num_branches"]
        assert statements >= 0.99 and branches >= 0.98
        print(
            label, report[-3], f"{statements:.3%} statements, {branches:.3%} branches"
        )

    def outcomes(name):
        records = rows(name)
        values = {
            (t, i, m): (v, n, a, b)
            for t, i, m, v, seconds, n, a, b in records
            if n == 320 and isfinite(v)
        }
        assert len(values) == len(records) == 10000
        return values

    assert (
        outcomes("venv-scalar.jsonl")
        == outcomes("check-scalar.jsonl")
        == outcomes("../scalar.jsonl")
    )
    print("Scalar losses and selection counts identical across builds.")
    mutants = json.loads((root / "mutants.json").read_text())
    assert len(mutants) > len(
        json.loads((root.parent.parent / "mutation.json").read_text())
    )
    print(
        "Mutations",
        len(mutants),
        "detected",
        sum(r["detected"] for r in mutants),
        "timeouts",
        sum(r["reason"] == "timeout" for r in mutants),
    )
    suite = rows("suite.jsonl")
    assert len(suite) == 220

    def compare(task, method, values, reference):
        assert values.keys() == reference.keys() == set(range(10))
        print(
            task,
            method,
            median(values.values()),
            median(reference.values()),
            "wins",
            sum(values[i] < reference[i] for i in values),
        )

    for task in sorted({r[0] for r in suite}):
        multi = task in ("zdt1", "wfg1")
        ref = "pymoo" if multi else "scipy"
        groups = {}
        for t, i, m, v, _, n in suite:
            if t == task:
                assert n == (1200 if multi else 1800) and isfinite(v)
                groups.setdefault(m, {})[i] = v
        reference = groups.pop(ref)
        for m, v in groups.items():
            compare(task, m, v, reference)
    science = json.loads((root / "science.json").read_text())
    symbolic = rows("symbolic.jsonl")
    for task in (1, 5):
        reference = {
            i: v
            for t, i, m, v, *_ in symbolic
            if t == task and m == "gplearn" and i < 10
        }
        values = {
            i: sqrt(v)
            for t, i, n, v, _ in science["symbolic"]
            if t == f"nguyen{task}" and n == 2560
        }
        compare(task, "lexicase RMSE", values, reference)
    print("Decay MSE", science["ode"]["test_mse"], science["ode"]["pysindy_mse"])


if __name__ == "__main__":
    check(Path("proof/mac/m90"))
