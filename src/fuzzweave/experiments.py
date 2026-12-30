"""Resume independent, seeded trials in input order with an atomic result cache."""

import json
from collections.abc import Callable, Sequence
from concurrent.futures import Executor
from pathlib import Path
from tempfile import NamedTemporaryFile

from .core import _number


def trials(
    folder: Path,
    seeds: Sequence[int],
    evaluate: Callable[[int], float],
    *,
    executor: Executor | None = None,
) -> list[float]:
    """Use a dedicated directory per immutable experiment definition."""
    if any(type(s) is not int for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("distinct integer seeds required")
    folder.mkdir(parents=True, exist_ok=True)
    saved: dict[int, float] = {}
    for seed in seeds:
        path = folder / f"{seed}.json"
        if path.exists():
            record = json.loads(path.read_text())
            if record["seed"] != seed:
                raise ValueError("checkpoint mismatch")
            saved[seed] = _number(record["value"])
    pending = [s for s in seeds if s not in saved]
    values = (
        map(evaluate, pending) if executor is None else executor.map(evaluate, pending)
    )
    for seed, value in zip(pending, values, strict=True):
        saved[seed] = _number(value)
        with NamedTemporaryFile("w", dir=folder, delete=False) as f:
            json.dump({"seed": seed, "value": saved[seed]}, f)
        Path(f.name).replace(folder / f"{seed}.json")
    return [saved[s] for s in seeds]
