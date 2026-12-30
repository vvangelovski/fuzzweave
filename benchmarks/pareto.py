"""Biobjective convex front with a known optimum."""

import json
import random
import time

from deap import base, creator, tools

from fuzzweave import Search
from fuzzweave.pareto import Solution, area, nsga2

creator.create("LossPair", base.Fitness, weights=(-1.0, -1.0))
creator.create("Pair", list, fitness=creator.LossPair)


def deap_run(seed, obj):
    random.seed(seed)
    pop = [creator.Pair([random.random(), random.random()]) for _ in range(40)]
    for p in pop:
        p.fitness.values = obj(p)
    pop = tools.selNSGA2(pop, 40)
    for _ in range(29):
        children = [creator.Pair(p) for p in tools.selTournamentDCD(pop, 40)]
        for a, b in zip(children[::2], children[1::2], strict=True):
            tools.cxSimulatedBinaryBounded(a, b, eta=15, low=0.0, up=1.0)
        for p in children:
            tools.mutPolynomialBounded(p, eta=15, low=0.0, up=1.0, indpb=0.5)
            p.fitness.values = obj(p)
        pop = tools.selNSGA2(pop + children, 40)
    return tuple(Solution(tuple(p), p.fitness.values) for p in pop)


def trial(seed, method):
    calls = 0

    def obj(x):
        nonlocal calls
        calls += 1
        return x[0] ** 2 + x[1] ** 2, (1 - x[0]) ** 2 + x[1] ** 2

    start = time.perf_counter()
    pop = (
        deap_run(seed, obj)
        if method == "deap"
        else nsga2(obj, [(0, 1)] * 2, config=Search(seed, 40, 30))
    )
    elapsed = time.perf_counter() - start
    if calls != 1200:
        raise AssertionError(calls)
    return {
        "seed": seed,
        "method": method,
        "calls": calls,
        "area": area(pop, (1.1, 1.1)),
        "seconds": elapsed,
        "points": [s.point for s in pop],
    }


if __name__ == "__main__":
    rows = [
        trial(i, k)
        for i in range(40)
        for k in (["deap", "fw"] if i % 2 else ["fw", "deap"])
    ]
    print(json.dumps(rows))
