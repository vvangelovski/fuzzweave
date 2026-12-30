"""Optional NumPy path. Cache memberships when fitting the same rows repeatedly."""

from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .core import Axis, Model


@dataclass(frozen=True, slots=True, eq=False)
class Plan:
    """An input snapshot bound to one grid. Build via prepare()."""

    axes: tuple[Axis, ...]
    _index: NDArray[np.intp]
    _weight: NDArray[np.float64]

    def __call__(self, model: Model) -> NDArray[np.float64]:
        if model.axes != self.axes:
            raise ValueError("grid mismatch")
        z = np.asarray(model.values, dtype=np.float64)
        result = np.zeros(self._index.shape[1], dtype=np.float64)
        for index, weight in zip(self._index, self._weight, strict=True):
            result += z[index] * weight
        return result


def prepare(model: Model, rows: Any, *, max_entries: int = 8_000_000) -> Plan:
    """Precompute sparse interpolation for a finite numeric matrix of shape (n,d)."""
    x = np.asarray(rows)
    d = len(model.axes)
    if x.ndim != 2 or x.shape[1] != d:
        raise ValueError("expected one column per axis")
    if x.dtype.kind not in "iuf":
        raise TypeError("expected a real numeric array")
    n = len(x)
    corners = 1 << d
    if type(max_entries) is not int or max_entries <= 0 or n * corners > max_entries:
        raise ValueError("plan too large, split into smaller batches")
    x = x.astype(np.float64, copy=False)
    if not np.all(np.isfinite(x)):
        raise ValueError("non-finite input")
    base = np.zeros(n, dtype=np.intp)
    stride = 1
    parts = []
    for col in reversed(range(d)):
        knots = np.asarray(model.axes[col].knots)
        values = x[:, col].clip(knots[0], knots[-1])
        i = np.searchsorted(knots, values, side="right").clip(1, len(knots) - 1) - 1
        t = (values - knots[i]) / (knots[i + 1] - knots[i])
        base += i * stride
        parts.append(((0, 1 - t), (stride, t)))
        stride *= len(knots)
    index = np.empty((corners, n), dtype=np.intp)
    weight = np.ones((corners, n), dtype=np.float64)
    for j, combo in enumerate(product(*reversed(parts))):
        offset = 0
        for step, w in combo:
            offset += step
            weight[j] *= w
        index[j] = base + offset
    index.flags.writeable = False
    weight.flags.writeable = False
    return Plan(model.axes, index, weight)


def predict_many(model: Model, rows: Any) -> NDArray[np.float64]:
    """Evaluate a numeric matrix once."""
    return prepare(model, rows)(model)


@dataclass(frozen=True, slots=True, eq=False)
class Regression:
    """Reusable weighted squared-error objective over a fixed grid."""

    plan: Plan
    _target: NDArray[np.float64]
    _weights: NDArray[np.float64]

    def __call__(self, model: Model) -> float:
        residual = self.plan(model) - self._target
        return float(np.sum(self._weights * np.square(residual)))


def squared_error(
    model: Model,
    rows: Any,
    targets: Any,
    *,
    weights: Any = None,
    max_entries: int = 8_000_000,
) -> Regression:
    """Prepare a supervised fitness function. All arrays are snapshotted."""
    plan = prepare(model, rows, max_entries=max_entries)
    n = plan._index.shape[1]
    if not n:
        raise ValueError("empty training set")

    def vector(data: Any) -> NDArray[np.float64]:
        v = np.asarray(data)
        if v.shape != (n,) or v.dtype.kind not in "fiu":
            raise ValueError("expected one real value per row")
        values = v.astype(np.float64, copy=True)
        if not np.all(np.isfinite(values)):
            raise ValueError("non-finite value")
        values.flags.writeable = False
        return values

    y = vector(targets)
    ws = vector(weights) if weights is not None else np.ones(n)
    scale = np.max(ws)
    if np.min(ws) < 0 or scale <= 0:
        raise ValueError("use nonnegative weights with positive total")
    ws = ws / scale
    ws = ws / ws.sum()
    ws.flags.writeable = False
    return Regression(plan, y, ws)
