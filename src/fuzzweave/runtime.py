"""Standalone Python export and check-before-use release bundles."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from .core import Model, _number, _reject, _unique
from .fit import Constraints


def export_python(model: Model) -> str:
    """Emit standalone multilinear inference with a fixed grid and no third-party imports."""
    keys = tuple(str(a.name) for a in model.axes)
    knots = tuple(a.knots for a in model.axes)
    return f'''"""Generated dense Fuzzweave policy. Call predict(mapping)."""
from bisect import bisect_right
from math import isfinite, fsum

NAMES = {keys!r}
GRID = {knots!r}
VALUES = {model.values!r}


def predict(inputs):
    if set(inputs) != set(NAMES):
        raise ValueError("input mismatch")
    terms = [(0, 1.0)]
    for name, knots in zip(NAMES, GRID, strict=True):
        x = inputs[name]
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not isfinite(x):
            raise ValueError("invalid input")
        x = min(max(float(x), knots[0]), knots[-1])
        n = len(knots)
        i = min(n - 2, bisect_right(knots, x) - 1)
        t = (x - knots[i]) / (knots[i + 1] - knots[i])
        terms = [
            (k * n + j, w * v)
            for k, w in terms
            for j, v in ((i, 1 - t), (i + 1, t))
            if v
        ]
    return fsum(VALUES[k] * w for k, w in terms)
'''


@dataclass(frozen=True, slots=True)
class Release:
    model: Model
    constraints: Constraints
    allowed: tuple[float, float]

    def __post_init__(self) -> None:
        lo, hi = map(_number, self.allowed)
        if min(self.model.values) < lo or max(self.model.values) > hi:
            raise ValueError("output outside release limits")
        self.constraints.check(self.model)
        object.__setattr__(self, "allowed", (lo, hi))

    def predict(self, inputs: Mapping[str, float]) -> float:
        return self.model.predict(inputs)

    def to_json(self) -> str:
        return json.dumps(
            {
                "format": "release/1",
                "model": json.loads(self.model.to_json()),
                "directions": self.constraints.directions,
                "caps": self.constraints.caps,
                "allowed": self.allowed,
            },
            allow_nan=False,
        )

    @classmethod
    def from_json(cls, text: str) -> Release:
        obj = json.loads(text, object_pairs_hook=_unique, parse_constant=_reject)
        if (
            not isinstance(obj, dict)
            or set(obj) != {"format", "model", "directions", "caps", "allowed"}
            or obj["format"] != "release/1"
        ):
            raise ValueError("bad release")
        return cls(
            Model.from_json(json.dumps(obj["model"])),
            Constraints(obj["directions"], obj["caps"]),
            obj["allowed"],
        )

    def activate(self, path: Path) -> None:
        """Atomically replace one local file. Keep previous releases separately."""
        with NamedTemporaryFile(
            "w", encoding="utf8", dir=path.parent, delete=False
        ) as stream:
            temp = Path(stream.name)
            try:
                stream.write(self.to_json())
                stream.close()
                if self.from_json(temp.read_text(encoding="utf8")) != self:
                    raise ValueError("release verification failed")
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)


def build_module(model: Model, directory: Path) -> Path:
    """Build an isolated source module and matching bytecode in a new directory."""
    import py_compile

    directory.mkdir(parents=True, exist_ok=False)
    source = directory / "policy.py"
    source.write_text(export_python(model), encoding="utf-8")
    py_compile.compile(
        str(source),
        dfile="policy.py",
        doraise=True,
        invalidation_mode=py_compile.PycInvalidationMode.CHECKED_HASH,
    )
    return source
