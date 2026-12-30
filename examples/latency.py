"""Fit a monotone response surface to noisy synthetic service latencies."""

import numpy as np

from fuzzweave import Axis, Constraints, Model, Search, envelope, fit
from fuzzweave.batch import squared_error


def generate(rng, n):
    x = rng.uniform((0, 0), (100, 200), size=(n, 2))
    latency = (
        8
        + 0.18 * x[:, 0]
        + 0.0015 * x[:, 1] ** 2
        + 0.002 * x[:, 0] * x[:, 1]
        + rng.normal(0, 2, n)
    )
    return x, latency


def main():
    m = Model(
        (
            Axis("cpu", (0.0, 50.0, 100.0), ("low", "busy", "saturated")),
            Axis("queue", (0.0, 100.0, 200.0), ("short", "medium", "long")),
        ),
        (30.0,) * 9,
    )
    rng = np.random.default_rng(98)
    training = squared_error(m, *generate(rng, 1000))
    test = squared_error(m, *generate(rng, 5000))
    constraints = Constraints((("cpu", 1), ("queue", 1)))
    result = fit(
        m,
        training,
        bounds=(0.0, 150.0),
        config=Search(100, generations=120),
        constraints=constraints,
    )
    print("Held-out RMSE in ms", test(result.best) ** 0.5)
    print("Constant baseline RMSE in ms", test(m) ** 0.5)
    print(envelope(result.best, {"cpu": (40.0, 70.0), "queue": (5.0, 120.0)}))
    print(result.best.to_json())


if __name__ == "__main__":
    main()
