"""Summarize saved measurements using the standard library."""

import json
from collections import defaultdict
from pathlib import Path
from statistics import median
from sys import argv

root = Path(argv[1] if len(argv) > 1 else "proof")


def read(name):
    return [json.loads(s) for s in (root / (name + ".jsonl")).read_text().splitlines()]


groups = defaultdict(dict)


def add(task, seed, method, score, seconds):
    group = groups[str(task), method]
    assert seed not in group
    group[seed] = score, seconds * 1000


for name, n in [("search", 640), ("suite", 130), ("symbolic", 80)]:
    rows = read(name)
    assert len(rows) == n
    for row in rows:
        add(*row[:5])
for r in read("control")[1:]:
    add("control", r["seed"], r["method"], max(r["held_out"]), r["seconds"])
for r in read("design"):
    assert len(r["scores"]) == 24
    add("design", r["seed"], r["method"], min(r["scores"]), r["seconds"])
for r in json.loads((root / "nsga2.json").read_text()):
    add("area", r["seed"], r["method"], r["area"], r["seconds"])
print("problem method seeds median-score median-ms")
for (task, m), group in sorted(groups.items()):
    n = (
        40
        if task in ("area", "design")
        else 10
        if task.startswith(("bbob", "cec", "zdt", "wfg"))
        else 20
    )
    assert set(group) == set(range(n))
    a, b = zip(*group.values(), strict=True)
    print(task, m, n, f"{median(a):.7g}", f"{median(b):.5g}")
print("Trials", sum(map(len, groups.values())))
for bits in [32, 64]:
    rows = [r for r in read("export") if r[1] == bits]
    print(bits, sum(r[3] for r in rows), max(r[4] for r in rows))
print(
    "Max curve/centroid error",
    max(json.loads((root / "fuzzy.json").read_text()).values()),
)
for name in ("native", "free"):
    py, rs = read(name)
    print(name, py, rs, py[2] / rs[2])
mut = json.loads((root / "mutation.json").read_text())
print("Detected", sum(r["detected"] for r in mut), len(mut))
