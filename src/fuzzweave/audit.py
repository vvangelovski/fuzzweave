"""Structural checks for dense policies and empirical searches over arbitrary ones."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from random import Random
from statistics import fmean

from .core import Model, _number
from .search import Search, Vector
from .sensitivity import Point, envelope
from .strategies import optimize


@dataclass(frozen=True, slots=True)
class Violation:
    point: Point
    excess: float


def counterexample(
    model: Model, box: Mapping[str, tuple[float, float]], allowed: tuple[float, float]
) -> Violation | None:
    lo, hi = map(_number, allowed)
    if lo > hi:
        raise ValueError("invalid range")
    result = envelope(model, box)
    lower = lo - result.minimum.output
    upper = result.maximum.output - hi
    if max(lower, upper) <= 0:
        return None
    return (
        Violation(result.minimum, lower)
        if lower > upper
        else Violation(result.maximum, upper)
    )


def adversary(
    residual: Callable[[Mapping[str, float]], float],
    bounds: Mapping[str, tuple[float, float]],
    *,
    config: Search,
) -> Violation | None:
    """Find a positive signed residual. Failure to find one proves nothing."""
    names = tuple(sorted(bounds))

    def objective(x: Vector) -> float:
        return -_number(residual(dict(zip(names, x, strict=True))))

    r = optimize(objective, [bounds[k] for k in names], method="de", config=config)
    if r.loss >= 0:
        return None
    witness = Point(tuple(zip(names, r.best, strict=True)), -r.loss)
    return Violation(witness, -r.loss)


def slopes(model: Model) -> dict[str, float]:
    """Maximum absolute partial derivative on each axis, between knots."""
    result = {}
    for a in model.axes:
        result[a.name] = max(
            abs(model.values[i] - model.values[i - line.step])
            / (a.knots[k + 1] - a.knots[k])
            for line in model._lines(a.name)
            for k, i in enumerate(line[1:])
        )
    return result


def propagate(
    model: Model, center: Mapping[str, float], radii: Mapping[str, float]
) -> tuple[float, float]:
    if set(center) != set(radii) or any(_number(v) < 0 for v in radii.values()):
        raise ValueError("invalid uncertainty")
    bounds = envelope(
        model, {k: (_number(v) - radii[k], v + radii[k]) for k, v in center.items()}
    )
    return bounds.minimum.output, bounds.maximum.output


def paired_interval(
    reference: Sequence[float],
    candidate: Sequence[float],
    *,
    seed: int,
    repetitions: int = 2000,
) -> tuple[float, float, float]:
    """Mean improvement, 2.5th and 97.5th paired bootstrap percentiles."""
    differences = [
        _number(_number(a) - _number(b))
        for a, b in zip(reference, candidate, strict=True)
    ]
    if not differences or repetitions < 40:
        raise ValueError("insufficient data or draws")
    rng = Random(seed)
    samples = sorted(
        fmean(rng.choices(differences, k=len(differences))) for _ in range(repetitions)
    )
    tail = repetitions // 40
    return fmean(differences), samples[tail], samples[-tail - 1]


def refine[T](
    train: Callable[[tuple[Point, ...]], T],
    challenge: Callable[[T], Point | None],
    *,
    rounds: int = 5,
) -> tuple[T, tuple[Point, ...], Point | None]:
    """Feed new labelled witnesses to a trainer. Return any remaining witness."""
    if type(rounds) is not int or rounds < 0:
        raise ValueError("invalid refinement budget")
    examples: tuple[Point, ...] = ()
    for i in range(rounds + 1):
        policy = train(examples)
        point = challenge(policy)
        if point is None or point in examples or i == rounds:
            return policy, examples, point
        examples += (point,)
    raise AssertionError("unreachable")
