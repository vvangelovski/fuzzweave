"""Adaptive minimizers sharing an exact objective-call budget."""

from collections.abc import Callable
from math import ceil, log, pi, sqrt, tan
from random import Random

from .core import _number
from .search import Result, Search, Vector
from .strategies import Bounds, box, project


def adaptive(
    loss: Callable[[Vector], float],
    bounds: Bounds,
    *,
    method: str,
    config: Search,
    trace: list[str] | None = None,
) -> Result[Vector]:
    limits = box(bounds)
    n = len(limits)
    size = config.population
    if size < 6 or method not in (
        "jade",
        "shade",
        "active",
        "portfolio",
        "lshade",
        "jso",
        "de_portfolio",
    ):
        raise ValueError("need a supported strategy and at least six candidates")
    rng = Random(config.seed)

    def fresh() -> Vector:
        return tuple(rng.random() for _ in limits)

    pop = [fresh() for _ in range(size)]

    def evaluate(u: Vector) -> float:
        return _number(loss(project(u, limits)))

    values = list(map(evaluate, pop))
    archive: list[Vector] = []
    memory = {"jade": [(0.5, 0.5)], "shade": [(0.5, 0.5)] * 6}
    shrinking = method in ("lshade", "jso")
    memory["lshade"] = [(0.5, 0.5)] * 6
    memory["jso"] = [(0.3, 0.8)] * 6
    budget = size * config.generations
    spent = size
    cursor = 0
    best = min(values)
    leader = pop[values.index(best)]
    hist = [best]
    stale = 0
    arms = ["jade", "shade", "active"] if method == "portfolio" else [method]
    if method == "de_portfolio":
        arms = ["jade", "shade"]
    trials = dict.fromkeys(arms, 0)
    rewards = dict.fromkeys(arms, 0.0)
    cma_stale = 0
    if "active" in arms:
        import numpy as np

        from .covariance import CMA

        state = CMA(n, size)
    while spent < budget:
        epoch = len(hist)
        progress = spent / budget
        batch = min(size, budget - spent)
        arm = max(
            arms,
            key=lambda a: (
                rewards[a] / trials[a] + sqrt(2 * log(epoch) / trials[a])
                if trials[a]
                else float("inf")
            ),
        )
        trials[arm] += 1
        if trace is not None:
            trace.append(arm)
        if arm == "active":
            if cma_stale >= 10 or state.sigma < 1e-10:
                state = CMA(n, size)
                state.mean = np.asarray(fresh())
                cma_stale = 0
            elif trials[arm] == 1:
                state.mean = np.asarray(leader)
            # Reflect proposals across box edges, including repeated overshoots.
            xs = state.ask(rng, reflect=True)
            scores = list(map(evaluate, xs))
            state.tell(xs, scores, negative=True)
            cma_stale = 0 if min(scores) < best else cma_stale + 1
            ranked = sorted(
                zip(values + scores, pop + xs, strict=True), key=lambda pair: pair[0]
            )[:size]
            values = [v for v, _ in ranked]
            pop = [p for _, p in ranked]
        else:
            order = sorted(range(size), key=values.__getitem__)
            wins = []
            updated = pop.copy()
            old_archive = archive.copy()
            for i, x in enumerate(pop[:batch]):
                mf, mc = rng.choice(memory[arm])
                cr = min(1.0, max(0.0, rng.gauss(mc, 0.1)))
                f = 0.0
                while f <= 0:
                    f = min(1.0, mf + 0.1 * tan(pi * (rng.random() - 0.5)))
                k = max(
                    2,
                    ceil(
                        size
                        * (
                            0.1
                            if arm == "jade"
                            else rng.uniform(2 / size, max(0.2, 2 / size))
                        )
                    ),
                )
                weight = 1.0
                if arm == "jso":
                    k = max(2, ceil(size * (0.25 - 0.125 * progress)))
                    cr = max(
                        cr, 0.7 if progress < 0.25 else 0.6 if progress < 0.5 else 0.0
                    )
                    if progress < 0.6:
                        f = min(0.7, f)
                    weight = 0.7 if progress < 0.2 else 0.8 if progress < 0.4 else 1.2
                p = pop[rng.choice(order[:k])]
                a = rng.choice([j for j in range(size) if j != i])
                b = rng.choice(
                    [v for j, v in enumerate(pop) if j not in (i, a)] + old_archive
                )
                forced = rng.randrange(n)
                child = []
                for j, t in enumerate(x):
                    y = (
                        t + f * (weight * (p[j] - t) + pop[a][j] - b[j])
                        if j == forced or rng.random() < cr
                        else t
                    )
                    child.append(t / 2 if y < 0 else (1 + t) / 2 if y > 1 else y)
                u = tuple(child)
                score = evaluate(u)
                if score < values[i]:
                    wins.append((f, cr, values[i] - score if arm != "jade" else 1.0))
                    archive.append(x)
                    values[i], updated[i] = score, u
            pop = updated
            if shrinking:
                size = round(
                    config.population
                    - (config.population - 4) * (spent + batch) / budget
                )
                keep = sorted(range(len(values)), key=values.__getitem__)[:size]
                pop = [pop[i] for i in keep]
                values = [values[i] for i in keep]
            if len(archive) > size:
                archive = rng.sample(archive, size)
            if wins:
                new_f = sum(w * f * f for f, c, w in wins) / sum(
                    w * f for f, c, w in wins
                )
                new_c = sum(w * c for f, c, w in wins) / sum(w for f, c, w in wins)
                if arm == "jade":
                    mf, mc = memory[arm][0]
                    memory[arm][0] = (0.9 * mf + 0.1 * new_f, 0.9 * mc + 0.1 * new_c)
                else:
                    memory[arm][cursor] = (new_f, new_c)
                    cursor = (cursor + 1) % len(memory[arm])
        spent += batch
        now = min(values)
        rewards[arm] += (best - now) / max(abs(best), abs(now), 1e-15)
        stale = stale + 1 if now >= best else 0
        best = now
        leader = pop[values.index(now)]
        hist.append(best)
        if config.patience and stale >= config.patience:
            break
    return Result(project(leader, limits), best, tuple(hist), spent, config)
