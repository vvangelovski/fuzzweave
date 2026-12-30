"""Tune a constrained irrigation policy in a synthetic closed loop."""

from dataclasses import dataclass

from fuzzweave import Axis, Model, Search, evaluate, minimize

from .weather import clamp, scenarios, score


@dataclass(frozen=True)
class Feedback:
    target: float
    gain: float
    discount: float

    def __call__(self, m, r):
        return clamp(self.gain * (self.target - m) - self.discount * r)


def controller(x, family, cap):
    if family == "feedback":
        return Feedback(
            x[0], 10 * x[1], min(cap, 3 * x[2]) if cap is not None else 3 * x[2]
        )
    if family != "fuzzy":
        raise ValueError(family)

    def knots(xs):
        return tuple(0.9 * v + 0.05 * i for i, v in enumerate(sorted(xs)))

    axes = (
        Axis("moisture", knots(x[9:12]), ("dry", "normal", "wet")),
        Axis("forecast", knots(x[12:]), ("little", "some", "heavy")),
    )
    values = list(x[:9])
    for i in range(9):
        if i % 3:
            values[i] = min(values[i], values[i - 1])
        if i >= 3:
            values[i] = min(values[i], values[i - 3])
    p = Model(axes, tuple(values))
    return p if cap is None else p.limit("forecast", cap)


def train(cases, config, family="fuzzy", cap=0.25):
    def objective(x):
        return score(controller(x, family, cap), cases)[0]

    result = minimize(
        objective, [(0.0, 1.0)] * (3 if family == "feedback" else 15), config=config
    )
    return controller(result.best, family, cap), result


if __name__ == "__main__":
    model, result = train(
        scenarios(31, 4) + scenarios(32, 4, True),
        Search(42, population=16, generations=12),
    )
    print(result.evaluations, "evaluations", result.loss, "training loss")
    print(model.explain({"moisture": 0.42, "forecast": 0.2}))
    print(
        evaluate(
            model,
            {"regular": scenarios(33, 30), "shift": scenarios(34, 30, True)},
            lambda p, s: score(p, s)[0],
        )
    )
    print(model.to_json())
