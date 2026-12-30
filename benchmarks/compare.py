"""Equal-budget worker tuning using random search, DEAP and Fuzzweave."""

import argparse
import json
import random
import time
from importlib.metadata import version

from deap import base, creator, tools

from examples.workers import CONSTRAINTS, TEMPLATE, cost, feedback, workloads
from fuzzweave import Model, Search, evaluate, minimize

creator.create("WorkerLoss", base.Fitness, weights=(-1.0,))
creator.create("WorkerVector", list, fitness=creator.WorkerLoss)


def decode(x):
    return CONSTRAINTS.apply(Model(TEMPLATE.axes, tuple(x)))


def deap_search(initial, loss, seed, generations):
    state = random.getstate()
    random.seed(seed)
    try:
        parents = [creator.WorkerVector(row) for row in initial]
        for epoch in range(generations):
            if epoch:
                children = [
                    creator.WorkerVector(p)
                    for p in tools.selTournament(parents, len(parents), tournsize=3)
                ]
                for a, b in zip(children[::2], children[1::2], strict=True):
                    if random.random() < 0.8:
                        tools.cxSimulatedBinaryBounded(a, b, eta=15, low=1.0, up=12.0)
                for child in children:
                    tools.mutPolynomialBounded(
                        child, eta=15, low=1.0, up=12.0, indpb=1 / len(child)
                    )
            else:
                children = parents
            for child in children:
                child.fitness.values = (loss(child),)
            parents = tools.selBest(
                parents + children if epoch else children, len(initial)
            )
        return tuple(parents[0])
    finally:
        random.setstate(state)


def trial(index, pop, generations):
    seed = 5500000 + index
    rng = random.Random(seed)
    training = workloads(seed, 4)
    test = workloads(5600000 + index, 96)

    def fresh():
        return tuple(rng.uniform(1.0, 12.0) for _ in range(9))

    initial = [TEMPLATE.values] + [fresh() for _ in range(pop - 1)]

    def metrics(p):
        report = evaluate(p, test, cost)
        return {"losses": dict(report.losses), "risk": report.risk(0.4)}

    out = {"formula": metrics(feedback), "hand": metrics(TEMPLATE)}
    methods = ["random", "deap", "fuzzweave"]
    for method in methods[index % 3 :] + methods[: index % 3]:
        calls = 0

        def loss(x):
            nonlocal calls
            calls += 1
            return evaluate(decode(x), training, cost).risk(0.4)

        start = time.perf_counter()
        if method == "random":
            best = min(
                initial + [fresh() for _ in range(pop * (generations - 1))], key=loss
            )
        elif method == "deap":
            best = deap_search(initial, loss, seed, generations)
        else:
            best = minimize(
                loss,
                [(1.0, 12.0)] * 9,
                initial=initial,
                config=Search(seed, pop, generations, pop // 4, pop // 10),
            ).best
        elapsed = time.perf_counter() - start
        if calls != pop * generations:
            raise AssertionError(calls)
        model = decode(best)
        out[method] = {
            **metrics(model),
            "calls": calls,
            "seconds": elapsed,
            "model": json.loads(model.to_json()),
        }
    return {
        "index": index,
        "deap": version("deap"),
        "population": pop,
        "generations": generations,
        "results": out,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--start", type=int, default=0)
    args = parser.parse_args()
    with open(args.path, "x") as f:
        for i in range(args.start, args.start + args.trials):
            record = trial(i, 32, 32)
            print(json.dumps(record), file=f, flush=True)
