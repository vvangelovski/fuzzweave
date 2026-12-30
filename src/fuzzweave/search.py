"""Seeded mutation-only minimization with parent-side random number generation."""

from collections.abc import Callable, Iterable
from concurrent.futures import Executor
from dataclasses import dataclass
from random import Random

from .core import _number

type Vector = tuple[float, ...]


@dataclass(frozen=True, slots=True)
class Search:
    seed: int
    population: int = 32
    generations: int = 30
    survivors: int = 8
    immigrants: int = 3
    patience: int | None = None

    def __post_init__(self) -> None:
        for v in (
            self.seed,
            self.population,
            self.generations,
            self.survivors,
            self.immigrants,
        ):
            if type(v) is not int:
                raise TypeError("integer search settings required")
        if (
            self.generations < 1
            or not 1 <= self.survivors <= self.population
            or not 0 <= self.immigrants <= self.population
        ):
            raise ValueError("invalid search budget")
        if self.patience is not None and (
            type(self.patience) is not int or self.patience < 1
        ):
            raise ValueError("patience must be a positive integer")


@dataclass(frozen=True, slots=True)
class Result[T]:
    best: T
    loss: float
    history: tuple[float, ...]
    evaluations: int
    config: Search


def evolve[T](
    objective: Callable[[T], float],
    *,
    create: Callable[[Random], T],
    mutate: Callable[[T, Random], T],
    config: Search,
    initial: Iterable[T] = (),
    executor: Executor | None = None,
) -> Result[T]:
    """Minimize a pure objective over immutable candidates. Earlier ties survive."""
    rng = Random(config.seed)
    batch = list(initial)
    if len(batch) > config.population:
        raise ValueError("initial population too large")
    elite: list[tuple[float, T]] = []
    history: list[float] = []
    stale = 0
    for epoch in range(config.generations):
        if epoch:
            batch = [create(rng) for _ in range(config.immigrants)]
        while len(batch) < config.population:
            batch.append(mutate(rng.choice(elite)[1], rng) if elite else create(rng))
        scores = (
            map(objective, batch)
            if executor is None
            else executor.map(objective, batch)
        )
        ranked = elite + [
            (_number(score), item) for score, item in zip(scores, batch, strict=True)
        ]
        ranked.sort(key=lambda pair: pair[0])
        elite = ranked[: config.survivors]
        loss = elite[0][0]
        stale = stale + 1 if history and loss >= history[-1] else 0
        history.append(loss)
        if config.patience is not None and stale >= config.patience:
            break
    return Result(
        elite[0][1],
        elite[0][0],
        tuple(history),
        len(history) * config.population,
        config,
    )


def minimize(
    objective: Callable[[Vector], float],
    bounds: Iterable[tuple[float, float]],
    *,
    config: Search,
    initial: Iterable[Vector] = (),
    executor: Executor | None = None,
) -> Result[Vector]:
    """Search a finite box. Mutation changes at least one selected coordinate."""
    limits = tuple((_number(a), _number(b)) for a, b in bounds)
    if not limits:
        raise ValueError("empty box")
    for a, b in limits:
        if _number(b - a) <= 0:
            raise ValueError("bounds must increase")

    def create(rng: Random) -> Vector:
        return tuple(rng.uniform(a, b) for a, b in limits)

    def mutate(parent: Vector, rng: Random) -> Vector:
        sigma = rng.choice((0.015, 0.06, 0.2))
        n = len(limits)
        j = rng.randrange(n)
        return tuple(
            min(b, max(a, x + rng.gauss(0, sigma) * (b - a)))
            if i == j or rng.random() < 1 / n
            else x
            for i, (x, (a, b)) in enumerate(zip(parent, limits, strict=True))
        )

    seeds = tuple(tuple(map(_number, x)) for x in initial)
    for vector in seeds:
        if len(vector) != len(limits) or any(
            not a <= v <= b for v, (a, b) in zip(vector, limits, strict=True)
        ):
            raise ValueError("initial point outside box")
    return evolve(
        objective,
        create=create,
        mutate=mutate,
        config=config,
        initial=seeds,
        executor=executor,
    )
