"""Scalar process labs. All quantities are dimensionless simulation values."""

from collections.abc import Sequence
from math import exp

from .control import PID, Plant, Policy, Scenario, simulate
from .core import _number
from .hybrid import table
from .search import Vector


def lab(name: str) -> Plant:
    if name == "thermal":
        return Plant((0.0,), lambda x, u: ((u - x[0]) / 2 - 0.02 * x[0] ** 3,))
    if name == "microgrid":
        return Plant(
            (0.0,), lambda x, u: (1.3 * u - 0.8 * x[0] - 0.12 * x[0] * abs(x[0]),)
        )
    if name == "manufacturing":
        return Plant(
            (0.0,), lambda x, u: (max(0.0, u) - 0.7 * x[0] - 0.25 * x[0] ** 2,)
        )
    raise ValueError("unknown lab")


def twin(outputs: Vector, inputs: Vector) -> Plant:
    """Least-squares one-step ARX twin with no intercept."""
    if len(outputs) != len(inputs) + 1 or len(inputs) < 2:
        raise ValueError("alignment")
    x = tuple(map(_number, outputs[:-1]))
    y = tuple(map(_number, outputs[1:]))
    u = tuple(map(_number, inputs))

    def dot(a: Vector, b: Vector) -> float:
        return sum(i * j for i, j in zip(a, b, strict=True))

    xx, xu, uu, xy, uy = dot(x, x), dot(x, u), dot(u, u), dot(x, y), dot(u, y)
    det = xx * uu - xu * xu
    if det <= 1e-12 * xx * uu:
        raise ValueError("singular design")
    a, b = (xy * uu - xu * uy) / det, (xx * uy - xu * xy) / det
    return Plant((outputs[-1],), lambda state, v: (a * state[0] + b * v,), False)


def policies(dt: float) -> dict[str, Policy]:
    """Fixed policies for unit reference. LQR and MPC use a nominal first-order model."""
    a = exp(-dt / 2)
    b = 1 - a
    p = 1.0
    for _ in range(200):
        p = 1 + a * a * p * 0.1 / (0.1 + b * b * p)
    gain = a * b * p / (0.1 + b * b * p)
    fuzzy = table((-1.0, -0.1, 0.0, 0.1, 1.0), (-2.0, -0.5, 0.0, 0.5, 2.0))

    def predictive(e: float, i: float, d: float) -> float:
        def cost(u: float) -> float:
            state = 1 - e
            total = 0.0
            for _ in range(12):
                state = a * state + b * u
                total += (1 - state) ** 2 + 0.05 * (u - 1) ** 2
            return total

        return min((j / 4 for j in range(-12, 13)), key=cost)

    return {
        "pid": PID(2, 1, 0.05),
        "fuzzy": lambda e, i, d: 1 + fuzzy(e),
        "hybrid": lambda e, i, d: e + i + 0.4 * fuzzy(e),
        "lqr": lambda e, i, d: 1 + gain * e,
        "mpc": predictive,
    }


def compare(name: str, disturbances: Sequence[float]) -> dict[str, list[float]]:
    return {
        key: [
            simulate(
                lab(name), policy, Scenario(seed=i, disturbance=v, noise=0.01, delay=1)
            ).loss
            for i, v in enumerate(disturbances)
        ]
        for key, policy in policies(0.05).items()
    }


def chronological(values: Vector, cut: int) -> tuple[Vector, Vector, float]:
    """Preserve time order and report signed mean shift."""
    from statistics import fmean

    if not 0 < cut < len(values):
        raise ValueError("empty split")
    values = tuple(map(_number, values))
    return values[:cut], values[cut:], fmean(values[cut:]) - fmean(values[:cut])
