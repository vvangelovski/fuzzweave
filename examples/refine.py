"""Challenge a discovered expression with a fixed validation grid."""

from fuzzweave import Point, Search
from fuzzweave.audit import refine
from fuzzweave.symbolic import discover


def experiment(seed):
    previous = []

    def train(witnesses):
        xs = [*range(-5, 6), *(dict(p.inputs)["x"] for p in witnesses)]
        fit = discover(
            [{"x": x} for x in xs],
            list(map(abs, xs)),
            config=Search(seed, 64, 50),
            initial=previous[-1:],
        )
        previous.append(fit.best)
        return fit.best

    def challenge(policy):
        def error(x):
            return abs(policy.predict({"x": x}) - abs(x))

        x = max([i / 4 for i in range(-32, 33)], key=error)
        if error(x) > 1e-10:
            return Point((("x", x),), abs(x))
        return None

    result, points, pending = refine(train, challenge, rounds=3)

    baseline = previous[0]
    rounds = len(previous)
    control = baseline
    for _ in range(rounds - 1):
        control = discover(
            [{"x": x} for x in range(-5, 6)],
            list(map(abs, range(-5, 6))),
            config=Search(seed, 64, 50),
            initial=(control,),
        ).best

    def test(p):
        return max(
            abs(abs(x) - p.predict({"x": x}))
            for x in ((i + 0.13) / 11 for i in range(-132, 132))
        )

    return {
        "seed": seed,
        "before": test(baseline),
        "control": test(control),
        "control_tree": control.to_json(),
        "before_tree": baseline.to_json(),
        "evaluations_per_arm": rounds * 3200,
        "after": test(result),
        "added": len(points),
        "unresolved": pending is not None,
        "tree": result.to_json(),
    }


if __name__ == "__main__":
    import json

    print(json.dumps([experiment(i) for i in range(40)]))
