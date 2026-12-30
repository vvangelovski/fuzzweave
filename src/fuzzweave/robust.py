"""Paired evaluation across named scenarios."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from statistics import fmean

from .core import _name, _number


@dataclass(frozen=True, slots=True)
class Report:
    losses: tuple[tuple[str, float], ...]

    def __post_init__(self) -> None:
        values = tuple((_name(k), _number(v)) for k, v in self.losses)
        if not values or len(dict(values)) != len(values):
            raise ValueError("need unique named scenarios")
        object.__setattr__(self, "losses", values)

    @property
    def worst(self) -> tuple[str, float]:
        return max(self.losses, key=lambda p: p[1])

    @property
    def mean(self) -> float:
        return fmean(x for _, x in self.losses)

    def risk(self, weight: float = 0.5) -> float:
        """Convex combination of the mean and the worst scenario loss."""
        if not 0 <= _number(weight) <= 1:
            raise ValueError("weight outside [0,1]")
        return (1 - weight) * self.mean + weight * self.worst[1]

    def improvement_over(self, reference: Report) -> Report:
        previous = dict(reference.losses)
        if previous.keys() != dict(self.losses).keys():
            raise ValueError("unmatched scenarios")
        return Report(tuple((k, previous[k] - loss) for k, loss in self.losses))


def evaluate[T, S](
    model: T, scenarios: Mapping[str, S], loss: Callable[[T, S], float]
) -> Report:
    return Report(tuple((k, loss(model, s)) for k, s in scenarios.items()))
