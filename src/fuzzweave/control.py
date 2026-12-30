"""Scalar input, vector state simulation with explicit sampling."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from math import sin
from random import Random

from .core import Model, _number
from .search import Result, Search, Vector
from .strategies import optimize

type Dynamics = Callable[[Vector, float], Vector]
type Policy = Callable[[float, float, float], float]


def shift(x: Vector, v: Vector, h: float) -> Vector:
    return tuple(_number(a + h * b) for a, b in zip(x, v, strict=True))


@dataclass(frozen=True)
class Plant:
    initial: Vector
    dynamics: Dynamics
    continuous: bool = True

    def step(self, x: Vector, u: float, dt: float) -> Vector:
        if _number(dt) <= 0:
            raise ValueError("nonpositive step")
        f = self.dynamics
        a = f(x, _number(u))
        if not self.continuous:
            if len(a) != len(x):
                raise ValueError("state shape")
            return tuple(map(_number, a))
        b = f(shift(x, a, dt / 2), u)
        c = f(shift(x, b, dt / 2), u)
        d = f(shift(x, c, dt), u)
        return shift(
            x,
            tuple(
                (i + 2 * j + 2 * k + l) / 6
                for i, j, k, l in zip(a, b, c, d, strict=True)
            ),
            dt,
        )


def plant(name: str, gain: float = 1.0) -> Plant:
    models: dict[str, Plant] = {
        "motor": Plant(
            (0.0, 0.0),
            lambda x, u: (4 * x[1] - x[0], 2 * (gain * u - 2 * x[1] - 0.1 * x[0])),
        ),
        "spring": Plant(
            (0.0, 0.0), lambda x, u: (x[1], gain * u - 2 * x[0] - 0.4 * x[1])
        ),
        "pendulum": Plant(
            (0.05, 0.0), lambda x, u: (x[1], 9.81 * sin(x[0]) + gain * u - 0.2 * x[1])
        ),
        "thermal": Plant((0.0,), lambda x, u: ((gain * u - x[0]) / 2,)),
        "tanks": Plant((0.0, 0.0), lambda x, u: (x[1] - x[0], gain * u - x[1])),
        "battery": Plant(
            (0.5,), lambda x, u: (max(0.0, min(1.0, x[0] + 0.01 * gain * u)),), False
        ),
        "hvac": Plant(
            (0.0, 0.0),
            lambda x, u: (0.1 * (x[1] - x[0]) - 0.05 * x[0], gain * u - x[1]),
        ),
        "oscillator": Plant(
            (0.0, 0.0), lambda x, u: (x[1], gain * u - 0.2 * x[1] - x[0] - x[0] ** 3)
        ),
    }
    return models[name]


@dataclass(frozen=True)
class PID:
    kp: float
    ki: float
    kd: float
    correction: Model | None = None

    def __call__(self, error: float, integral: float, derivative: float) -> float:
        return (
            self.kp * error
            + self.ki * integral
            + self.kd * derivative
            + (self.correction(error, derivative) if self.correction else 0.0)
        )


@dataclass(frozen=True)
class Scenario:
    dt: float = 0.05
    steps: int = 120
    setpoint: float = 1.0
    limit: float = 3.0
    noise: float = 0.0
    delay: int = 0
    disturbance: float = 0.0
    seed: int = 0

    def __post_init__(self) -> None:
        for x in (self.dt, self.setpoint, self.limit, self.noise, self.disturbance):
            _number(x)
        if (
            self.dt <= 0
            or self.steps < 1
            or self.limit <= 0
            or self.delay < 0
            or self.noise < 0
        ):
            raise ValueError("invalid scenario")


@dataclass(frozen=True)
class Trace:
    outputs: Vector
    commands: Vector
    iae: float
    energy: float
    overshoot: float
    settling: float

    @property
    def loss(self) -> float:
        return self.iae + 0.02 * self.energy + 2 * self.overshoot


def simulate(
    system: Plant,
    policy: Policy,
    case: Scenario = Scenario(),
    *,
    intervals: Sequence[float] | None = None,
    bias: float = 0.0,
) -> Trace:
    steps = (
        tuple(map(_number, intervals))
        if intervals is not None
        else (case.dt,) * case.steps
    )
    if len(steps) != case.steps or min(steps) <= 0:
        raise ValueError("invalid intervals")
    bias = _number(bias)
    x = system.initial
    integral = previous = 0.0
    rng = Random(case.seed)
    ys = []
    us = []
    for i, dt in enumerate(steps):
        error = case.setpoint - x[0] - bias - rng.gauss(0.0, case.noise)
        d = (error - previous) / steps[i - 1] if i else 0.0
        previous = error
        candidate = integral + dt * error
        value = _number(policy(error, candidate, d))
        u = min(case.limit, max(-case.limit, value))
        if (value - u) * error <= 0:
            integral = candidate
        us.append(u)
        applied = us[i - case.delay] if i >= case.delay else 0.0
        x = system.step(
            x, applied + (case.disturbance if i >= case.steps // 2 else 0.0), dt
        )
        ys.append(x[0])
    errors = [case.setpoint - v for v in ys]
    direction = 1 if case.setpoint >= system.initial[0] else -1
    last = max(
        (
            i + 1
            for i, e in enumerate(errors)
            if abs(e) > 0.02 * max(1.0, abs(case.setpoint))
        ),
        default=0,
    )
    return Trace(
        tuple(ys),
        tuple(us),
        sum(abs(e) * h for e, h in zip(errors, steps, strict=True)),
        sum(u * u * h for u, h in zip(us, steps, strict=True)),
        max(0.0, max(-direction * e for e in errors)),
        sum(steps[:last]),
    )


def scenarios_score(
    controller: Policy, cases: Mapping[str, tuple[Plant, Scenario]]
) -> dict[str, Trace]:
    return {k: simulate(p, controller, s) for k, (p, s) in cases.items()}


def tune(
    cases: Mapping[str, tuple[Plant, Scenario]],
    config: Search,
    *,
    correction: Model | None = None,
    fuzzy_only: bool = False,
) -> tuple[PID, Result[Vector]]:
    if not cases or (fuzzy_only and not correction):
        raise ValueError("no cases or missing grid")
    bounds = [] if fuzzy_only else [(0.0, 8.0), (0.0, 4.0), (0.0, 2.0)]
    if correction:
        bounds += [(-2.0, 2.0)] * len(correction.values)

    def decode(x: Vector) -> PID:
        gains = (0.0, 0.0, 0.0) if fuzzy_only else (x[0], x[1], x[2])
        table = (
            replace(correction, values=x if fuzzy_only else x[3:])
            if correction
            else None
        )
        return PID(*gains, table)

    def loss(x: Vector) -> float:
        return max(t.loss for t in scenarios_score(decode(x), cases).values())

    r = optimize(loss, bounds, method="de", config=config)
    return decode(r.best), r


def identify(
    outputs: Sequence[float], inputs: Sequence[float], dt: float
) -> tuple[float, float]:
    """Fit y[t+1]=a*y[t]+b*u[t] by least squares, return time constant and gain."""
    import numpy as np

    if len(outputs) != len(inputs) + 1 or len(inputs) < 2 or _number(dt) <= 0:
        raise ValueError("need aligned samples")
    design = np.asarray(list(zip(outputs[:-1], inputs, strict=True)), dtype=float)
    (a, b), _, rank, _ = np.linalg.lstsq(design, outputs[1:], rcond=None)
    if rank < 2 or not 0 < a < 1:
        raise ValueError("unidentified or unstable pole")
    return float(-dt / np.log(a)), float(b / (1 - a))
