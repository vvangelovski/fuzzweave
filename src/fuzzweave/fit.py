"""Fitting dense rule tables, including reusable post-load requirements."""

from collections.abc import Callable
from concurrent.futures import Executor
from dataclasses import dataclass, replace
from math import isclose

from .core import Model, _name, _number
from .search import Result, Search, Vector, minimize


@dataclass(frozen=True, slots=True)
class Constraints:
    """Per-axis direction (+1 or -1) and maximum single-input influence."""

    directions: tuple[tuple[str, int], ...] = ()
    caps: tuple[tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        directions = tuple((_name(k), d) for k, d in self.directions)
        caps = tuple((_name(k), _number(c)) for k, c in self.caps)
        if any(type(d) is not int or d not in (-1, 1) for _, d in directions):
            raise ValueError("directions must be +1 or -1")
        if any(c < 0 for _, c in caps):
            raise ValueError("negative cap")
        if len(dict(directions)) != len(directions) or len(dict(caps)) != len(caps):
            raise ValueError("duplicate constraint")
        object.__setattr__(self, "directions", directions)
        object.__setattr__(self, "caps", caps)

    def check(self, model: Model) -> None:
        for name, d in self.directions:
            if not model.monotone(name, increasing=d == 1):
                raise ValueError(f"direction violated on {name}")
        for name, cap in self.caps:
            value = model.influence(name)
            if value > cap and not isclose(value, cap, rel_tol=1e-12, abs_tol=1e-14):
                raise ValueError(f"influence exceeded on {name}")

    def apply(self, model: Model) -> Model:
        z = list(model.values)
        for name, d in self.directions:
            choose = max if d == 1 else min
            for line in model._lines(name):
                for i in line[1:]:
                    z[i] = choose(z[i - line.step], z[i])
        model = replace(model, values=tuple(z))
        for name, cap in self.caps:
            model = model.limit(name, cap)
        self.check(model)
        return model


@dataclass(frozen=True, slots=True)
class _Objective:
    template: Model
    constraints: Constraints
    loss: Callable[[Model], float]

    def decode(self, values: Vector) -> Model:
        return self.constraints.apply(replace(self.template, values=values))

    def __call__(self, values: Vector) -> float:
        return self.loss(self.decode(values))


def fit(
    template: Model,
    loss: Callable[[Model], float],
    *,
    bounds: tuple[float, float],
    config: Search,
    constraints: Constraints = Constraints(),
    executor: Executor | None = None,
) -> Result[Model]:
    """Tune consequents with fixed knots. The initial candidate is the repaired template."""
    objective = _Objective(template, constraints, loss)
    result = minimize(
        objective,
        [bounds] * len(template.values),
        config=config,
        initial=(template.values,),
        executor=executor,
    )
    return Result(
        objective.decode(result.best),
        result.loss,
        result.history,
        result.evaluations,
        result.config,
    )
