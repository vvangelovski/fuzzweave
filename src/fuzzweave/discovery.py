"""Lexicase symbolic search, physical residuals and sequential model discrimination."""

from collections.abc import Callable, Mapping, Sequence
from math import exp
from random import Random
from statistics import fmean

from .control import Plant
from .core import _number
from .search import Result, Search, Vector
from .symbolic import Expr


def _nodes(tree: Expr) -> list[Expr]:
    return [tree, *(v for child in tree.args for v in _nodes(child))]


def _replace(tree: Expr, index: int, value: Expr) -> Expr:
    if index == 0:
        return value
    index -= 1
    for j, a in enumerate(tree.args):
        if index < a.size:
            return Expr(
                tree.op,
                tree.args[:j] + (_replace(a, index, value),) + tree.args[j + 1 :],
            )
        index -= a.size
    raise IndexError(index)


def cross(a: Expr, b: Expr, rng: Random, limit: int) -> Expr:
    i = rng.randrange(a.size)
    source = _nodes(a)[i]
    options = [
        t
        for t in _nodes(b)
        if t.kind == source.kind and a.size - source.size + t.size <= limit
    ]
    return _replace(a, i, rng.choice(options)) if options else a


def lexicase(
    pool: Sequence[Expr],
    rows: Sequence[Mapping[str, float]],
    targets: Vector,
    *,
    config: Search,
    limit: int = 31,
    penalty: float = 0.0001,
    affine: bool = False,
    physical: Callable[[Expr], float] | None = None,
) -> Result[Expr]:
    """Breed a supplied tree library with typed crossover and Gaussian constant mutations."""
    if (
        not pool
        or not rows
        or len(rows) != len(targets)
        or len(pool) > config.population
        or any(p.kind != "real" or p.size > limit for p in pool)
        or _number(penalty) < 0
    ):
        raise ValueError("invalid symbolic population")
    rng = Random(config.seed)
    pop = list(pool) + rng.choices(pool, k=config.population - len(pool))
    best = float("inf")
    history = []
    leader = pop[0]
    stale = 0

    def calibrate(tree: Expr) -> Expr:
        """Least squares output scaling. Count both new operators and constants."""
        if not affine or tree.size + 4 > limit:
            return tree
        try:
            predictions = [tree.predict(row) for row in rows]
            center = fmean(predictions)
            scale = sum((v - center) ** 2 for v in predictions)
            if scale <= 1e-20:
                return tree
            slope = (
                sum((v - center) * y for v, y in zip(predictions, targets, strict=True))
                / scale
            )
            intercept = fmean(targets) - center * slope
            return Expr(
                "add",
                (
                    Expr("mul", (tree, Expr("const", value=slope))),
                    Expr("const", value=intercept),
                ),
            ).simplify()
        except ArithmeticError, ValueError:
            return tree

    def errors(p: Expr) -> Vector:
        try:
            loss = tuple(
                _number((p.predict(x) - y) ** 2)
                for x, y in zip(rows, targets, strict=True)
            )
            return loss + ((_number(physical(p)) ** 2,) if physical else ())
        except ArithmeticError, ValueError:
            return (float("inf"),) * (len(rows) + int(physical is not None))

    def pick(group: list[Expr], scores: list[Vector]) -> Expr:
        ids = list(range(len(group)))
        for j in rng.sample(range(len(scores[0])), len(scores[0])):
            minimum = min(scores[i][j] for i in ids)
            ids = [i for i in ids if scores[i][j] == minimum]
            if len(ids) == 1:
                break
        return group[rng.choice(ids)]

    for _ in range(config.generations):
        fitted = list(map(calibrate, pop))
        scores = list(map(errors, fitted))
        prior = best
        for p, values in zip(fitted, scores, strict=True):
            value = fmean(values) + penalty * p.size
            if value < best:
                best, leader = value, p
        history.append(best)
        stale = 0 if best < prior else stale + 1
        if config.patience and stale >= config.patience:
            break
        children = [
            leader,
            *rng.choices(pool, k=min(config.immigrants, config.population - 1)),
        ]
        while len(children) < config.population:
            parent = pick(pop, scores)
            donor = rng.choice(pool) if rng.random() < 0.4 else pick(pop, scores)
            if rng.random() < 0.25 and parent.size + donor.size + 1 <= limit:
                p = Expr(rng.choice(["add", "mul", "sub"]), (parent, donor))
            else:
                p = cross(parent, donor, rng, limit)
            constants = [(j, t) for j, t in enumerate(_nodes(p)) if t.op == "const"]
            if constants and rng.random() < 0.5:
                j, t = rng.choice(constants)
                p = _replace(
                    p, j, Expr("const", value=t.predict({}) + rng.gauss(0, 0.2))
                )
            children.append(p)
        pop = children
    if best == float("inf"):
        raise ValueError("no valid tree")
    return Result(
        leader, best, tuple(history), len(history) * config.population, config
    )


def symmetry(
    tree: Expr, row: Mapping[str, float], variable: str, *, odd: bool = False
) -> float:
    reflected = {**row, variable: -row[variable]}
    return tree.predict(reflected) - (-1 if odd else 1) * tree.predict(row)


def conservation(rates: Vector, weights: Vector) -> float:
    return sum(_number(x) * _number(w) for x, w in zip(rates, weights, strict=True))


def trajectory(rate: Expr, observed: Vector, dt: float) -> float:
    """Autonomous scalar ODE free-run MSE, initialized once."""
    if len(observed) < 2:
        raise ValueError("short trajectory")
    system = Plant((observed[0],), lambda x, u: (rate.predict({"x": x[0]}),))
    state = system.initial
    errors = []
    for y in observed[1:]:
        state = system.step(state, 0, dt)
        errors.append((state[0] - _number(y)) ** 2)
    return fmean(errors)


def discriminate(
    points: Mapping[Vector, float],
    models: Sequence[Callable[[Vector], float]],
    observe: Callable[[Vector], float],
    budget: float,
    noise: float = 1.0,
) -> tuple[list[tuple[Vector, float]], Vector]:
    """Choose maximum posterior disagreement per cost under Gaussian observation noise."""
    if (
        len(models) < 2
        or _number(noise) <= 0
        or _number(budget) < 0
        or any(_number(c) <= 0 for c in points.values())
    ):
        raise ValueError("invalid experiment")
    remaining = dict(points)
    logw = [0.0] * len(models)
    observations: list[tuple[Vector, float]] = []
    while True:
        weights = [exp(w - max(logw)) for w in logw]
        probs = tuple(w / sum(weights) for w in weights)
        candidates = {
            x: tuple(_number(m(x)) for m in models)
            for x, c in remaining.items()
            if c <= budget
        }
        if not candidates:
            return observations, probs

        def gain(
            x: Vector,
            probs: Vector = probs,
            candidates: dict[Vector, Vector] = candidates,
        ) -> float:
            terms = list(zip(probs, candidates[x], strict=True))
            mean = sum(p * y for p, y in terms)
            return sum(p * (y - mean) ** 2 for p, y in terms) / remaining[x]

        x = max(candidates, key=gain)
        y = _number(observe(x))
        observations.append((x, y))
        budget -= remaining.pop(x)
        logw = [
            w - 0.5 * ((v - y) / noise) ** 2
            for w, v in zip(logw, candidates[x], strict=True)
        ]
