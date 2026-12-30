import json
import math
import random
import time

import optuna

from fuzzweave.design import surrogate


def loss(x):
    return (
        (x[0] - 0.32) ** 2
        + (x[1] - 0.7) ** 2
        + 0.04 * math.sin(11 * x[0]) * math.cos(8 * x[1])
    )


def trial(seed, method):
    t = time.perf_counter()
    if method == "surrogate":
        scores = [y for x, y in surrogate(loss, [(0.0, 1.0)] * 2, budget=24, seed=seed)]
    elif method == "random":
        r = random.Random(seed)
        scores = [loss((r.random(), r.random())) for _ in range(24)]
    else:
        study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=seed))
        study.optimize(
            lambda s: loss(
                (s.suggest_float("a", 0.0, 1.0), s.suggest_float("b", 0.0, 1.0))
            ),
            n_trials=24,
        )
        scores = [s.value for s in study.trials]
    return {
        "seed": seed,
        "method": method,
        "seconds": time.perf_counter() - t,
        "scores": scores,
    }


if __name__ == "__main__":
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    for i in range(40):
        for m in ("surrogate", "random", "tpe"):
            print(json.dumps(trial(i, m)), flush=True)
