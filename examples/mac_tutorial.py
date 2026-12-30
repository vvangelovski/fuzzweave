"""Run from the checkout with PYTHONPATH=src python3.15 -m examples.mac_tutorial."""

from fuzzweave import Model, Search
from fuzzweave.adaptive import adaptive
from fuzzweave.hybrid import audit, counterfactual, envelope, train
from fuzzweave.spaces import Parameter, decode


def main():
    # Validation drives early stopping. Keep separate samples for final evaluation.
    samples = [(i / 40, (i / 40) ** 2) for i in range(41)]
    fit = train(samples[::2], samples[1::4], config=Search(7, 12, 5))
    model = Model.from_json(fit.best.to_json())
    holdout = samples[3::4]
    print("held-out MAE", sum(abs(model(x) - y) for x, y in holdout) / len(holdout))
    print(audit(model, [(x,) for x, _ in holdout]))
    print("unknown x", envelope(model, [None]))
    print("reach 0.5", counterfactual(model, (0.1,), 0.5))
    params = [
        Parameter("mode", ("off", "on")),
        Parameter("power", range(11), ("mode", "on")),
    ]

    def score(x):
        return (float(decode(params, x).get("power", 0)) - 7) ** 2

    out = adaptive(score, [(0.0, 1.0)] * 2, method="lshade", config=Search(7, 16, 20))
    print(decode(params, out.best), out.evaluations)
    assert out.evaluations == 320


if __name__ == "__main__":
    main()
