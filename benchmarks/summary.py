"""Aggregate paired trials. Positive improvements favor the named challenger."""

import argparse
import json
import random
from pathlib import Path
from statistics import mean, median


def paired(differences):
    rng = random.Random(34342)
    n = len(differences)
    samples = sorted(sum(rng.choices(differences, k=n)) / n for _ in range(3000))
    return {
        "mean_improvement": mean(differences),
        "interval": [samples[75], samples[2924]],
        "wins": sum(x > 0 for x in differences),
        "ties": differences.count(0),
    }


def aggregate(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if [r["index"] for r in rows] != list(range(len(rows))):
        raise ValueError("expected consecutive trials starting at zero")
    data = [r["results"] for r in rows]
    keys = list(data[0])
    report = {"trials": len(rows), "means": {}, "comparisons": {}}
    if "deap" in keys:
        for name in keys:
            report["means"][name] = {
                "risk": mean(r[name]["risk"] for r in data),
                **{
                    s: mean(r[name]["losses"][s] for r in data)
                    for s in data[0][name]["losses"]
                },
            }
            if "seconds" in data[0][name]:
                report["means"][name]["median_seconds"] = median(
                    r[name]["seconds"] for r in data
                )
            if name != "fuzzweave":
                report["comparisons"]["fuzzweave vs " + name] = paired(
                    [r[name]["risk"] - r["fuzzweave"]["risk"] for r in data]
                )
    else:
        report["wall_seconds"] = rows[-1]["elapsed"]
        for r in data:
            for k in keys:
                scores = {s: v[0] for s, v in r[k]["scores"].items()}
                scores["worst"] = max(scores.values())
                scores["novel_worst"] = max(scores[s] for s in ("low", "burst", "lag"))
                r[k] = scores
        for k in keys:
            report["means"][k] = {s: mean(r[k][s] for r in data) for s in data[0][k]}
        for challenger, reference in [
            ("fuzzy_both", "feedback_both"),
            ("fuzzy_both", "fuzzy_fault"),
            ("fuzzy_both", "fuzzy_cap"),
            ("feedback_both", "feedback_fault"),
            ("feedback_both", "feedback_cap"),
            ("fuzzy_fault", "feedback_fault"),
        ]:
            report["comparisons"][challenger + " vs " + reference] = {
                s: paired([r[reference][s] - r[challenger][s] for r in data])
                for s in ("worst", "novel_worst", "regular", "shift", "lag", "burst")
            }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    print(json.dumps(aggregate(args.input), indent=2))
