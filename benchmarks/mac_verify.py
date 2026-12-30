"""Verify the archived trial counts, reference replay and serialization examples."""

import json
from pathlib import Path
from statistics import median

from fuzzweave import Model
from fuzzweave.symbolic import Expr


def verify(root: Path):
    def rows(name):
        return list(map(json.loads, (root / name).read_text().splitlines()))

    baseline = {(t, i): v for t, i, v in rows("before.jsonl")}
    historical = {
        (t, i): v
        for t, i, m, v, _, calls in rows("../suite.jsonl")
        if m == "fw" and calls == 1200
    }
    assert len(historical) == 20
    assert max(abs(v - baseline[k]) for k, v in historical.items()) < 1e-12
    operators = rows("operators.jsonl")
    assert (
        len(operators)
        == len({(t, i, m) for t, i, v, m, n in operators if n == 1200})
        == 120
    )
    for task in ("zdt1", "wfg1", "convex"):
        score = median(v for t, i, v, m, n in operators if t == task and m == "final")
        old = median(v for (t, i), v in baseline.items() if t == task)
        assert score > old if task == "convex" else score < old
        if task == "zdt1":
            assert score < 0.18
        print(task, old, score)
    scalar = rows("scalar.jsonl")
    assert (
        len(scalar)
        == len({(t, i, m) for t, i, m, v, s, n, a, b in scalar if n == 320})
        == 10000
    )
    assert all(
        a + b == 19 and a * b > 0
        for t, i, m, v, s, n, a, b in scalar
        if m == "de_portfolio"
    )
    for cls, file in [(Model, "model-v3.json"), (Expr, "expr-v3.json")]:
        raw = (root / file).read_text()
        assert cls.from_json(raw).to_json() == raw
    print("Verified 10000 scalar trials, 120 operator trials and both JSON fixtures.")


if __name__ == "__main__":
    verify(Path("proof/mac"))
