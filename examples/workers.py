"""Scale a queue's worker pool under uncertain arrivals and one-step startup."""

from math import sin
from random import Random

from fuzzweave import Axis, Constraints, Model, Search, evaluate, fit

TEMPLATE = Model(
    (
        Axis("queue", (0.0, 30.0, 120.0), ("empty", "busy", "backed_up")),
        Axis("arrivals", (0.0, 25.0, 60.0), ("quiet", "normal", "peak")),
    ),
    (1.0, 4.0, 7.0, 3.0, 6.0, 9.0, 6.0, 9.0, 12.0),
)
CONSTRAINTS = Constraints(
    directions=(("queue", 1), ("arrivals", 1)), caps=(("arrivals", 6.0),)
)


def workloads(seed, count, steps=48):
    rng = Random(seed)
    cases = {"normal": [], "surge": [], "missing": []}
    for _ in range(count):
        phase = rng.random() * 6.28
        amplitude = rng.uniform(15, 29)
        rates = [
            max(0, round(26 + amplitude * sin(phase + i / 6) + rng.gauss(0, 6)))
            for i in range(steps)
        ]
        cases["normal"].append([(r, r) for r in rates])
        cases["surge"].append(
            [(r + 40, r + 40) if 12 <= i < 24 else (r, r) for i, r in enumerate(rates)]
        )
        cases["missing"].append(
            [(r, 0 if 12 <= i < 24 else r) for i, r in enumerate(rates)]
        )
    return cases


def cost(controller, series):
    total = 0.0
    for trace in series:
        queue, workers = 0, 4
        for arrivals, observed in trace:
            queue = max(0, queue + arrivals - 8 * workers)
            desired = max(1, min(12, round(controller(queue, observed))))
            total += workers + 0.20 * queue + 0.45 * abs(desired - workers)
            workers = desired
        total += queue
    return total / sum(map(len, series))


def feedback(queue, observed):
    return (queue + observed) / 8


def train(seed=7):
    training = workloads(seed, 3)

    def loss(model):
        return evaluate(model, training, cost).risk(0.4)

    return fit(
        TEMPLATE,
        loss,
        bounds=(1.0, 12.0),
        config=Search(seed, population=24, generations=20),
        constraints=CONSTRAINTS,
    )


if __name__ == "__main__":
    result = train()
    unseen = workloads(999, 100)
    for name, p in [("formula", feedback), ("hand", TEMPLATE), ("fitted", result.best)]:
        print(name, evaluate(p, unseen, cost))
    print(result.best.explain({"queue": 12.0, "arrivals": 32.0}))
    print(result.best.to_json())
