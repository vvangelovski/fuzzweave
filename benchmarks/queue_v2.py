"""New seeds, same 1024 evaluations per optimizer. Reuse alpha benchmark policy decoder."""

import json
import random
import time

from examples.workers import cost, feedback, workloads
from fuzzweave import Search, evaluate, minimize
from fuzzweave.strategies import optimize

from .compare import deap_search, decode


def trial(i):
    seed = 6730000 + i
    train = workloads(seed, 4)
    test = workloads(6740000 + i, 96)
    methods = ["legacy", "ep", "cma", "de", "deap"]
    cfg = Search(seed, 32, 32)

    def risk(p):
        return evaluate(p, test, cost).risk(0.4)

    out = {"index": i, "formula": risk(feedback)}
    for name in methods[i % 5 :] + methods[: i % 5]:
        calls = 0

        def loss(x):
            nonlocal calls
            calls += 1
            return evaluate(decode(x), train, cost).risk(0.4)

        t = time.perf_counter()
        bounds = [(1.0, 12.0)] * 9
        if name == "deap":
            rng = random.Random(seed)
            x = deap_search(
                [tuple(rng.uniform(1.0, 12.0) for _ in bounds) for _ in range(32)],
                loss,
                seed,
                32,
            )
        elif name == "legacy":
            x = minimize(loss, bounds, config=cfg).best
        else:
            x = optimize(loss, bounds, method=name, config=cfg).best
        elapsed = time.perf_counter() - t
        if calls != 1024:
            raise AssertionError(calls)
        out[name] = {
            "seconds": elapsed,
            "risk": risk(decode(x)),
            "calls": calls,
            "vector": x,
        }
    return out


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        for row in pool.map(trial, range(120)):
            print(json.dumps(row), flush=True)
