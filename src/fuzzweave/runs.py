"""SQLite local experiment records plus JSON shards for independent workers."""

import json
import sqlite3
from collections.abc import Callable, Iterable, Sequence
from contextlib import closing
from pathlib import Path

from .core import _name, _number
from .search import Vector


def split(points: Sequence[Vector], workers: int) -> tuple[str, ...]:
    """Round-robin data shards. Store the original list to validate replies."""
    if workers < 1:
        raise ValueError("worker count")
    return tuple(
        json.dumps(
            [
                [i, tuple(map(_number, points[i]))]
                for i in range(j, len(points), workers)
            ],
            allow_nan=False,
        )
        for j in range(workers)
    )


def worker(shard: str, loss: Callable[[Vector], float]) -> str:
    """Objective supplied locally. Jobs contain numbers only."""
    outputs = []
    for i, values in json.loads(shard):
        point = tuple(map(_number, values))
        outputs.append([i, point, _number(loss(point))])
    return json.dumps(outputs, allow_nan=False)


def gather(points: Sequence[Vector], replies: Iterable[str]) -> Vector:
    found = {}
    for reply in replies:
        for i, point, value in json.loads(reply):
            if (
                type(i) is not int
                or not 0 <= i < len(points)
                or i in found
                or tuple(map(_number, point)) != tuple(points[i])
            ):
                raise ValueError("unmatched result")
            found[i] = _number(value)
    if len(found) != len(points):
        raise ValueError("incomplete results")
    return tuple(found[i] for i in range(len(points)))


class Journal:
    """Append-only by run name. One connection per operation."""

    def __init__(self, path: Path):
        self.path = path
        with closing(sqlite3.connect(path)) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS runs (name TEXT PRIMARY KEY, payload TEXT NOT NULL)"
            )

    def save(self, name: str, record: dict[str, object]) -> None:
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "INSERT INTO runs VALUES (?,?)",
                (_name(name), json.dumps(record, allow_nan=False)),
            )

    def load(self, name: str) -> dict[str, object]:
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute(
                "SELECT payload FROM runs WHERE name=?", (name,)
            ).fetchone()
            if row is None:
                raise KeyError(name)
            return dict(json.loads(row[0]))

    def names(self) -> tuple[str, ...]:
        with closing(sqlite3.connect(self.path)) as db:
            return tuple(
                r[0] for r in db.execute("SELECT name FROM runs ORDER BY rowid")
            )


def publish_batch(folder: Path, points: Sequence[Vector], workers: int) -> None:
    """Publish immutable JSON tasks on a shared filesystem under a new batch path."""
    shards = split(points, workers)
    folder.mkdir(parents=True, exist_ok=False)
    for i, payload in enumerate(shards):
        (folder / f"{i}.job").write_text(payload, encoding="utf8")
    (folder / "ready").write_text(str(workers), encoding="ascii")


def run_shard(folder: Path, index: int, loss: Callable[[Vector], float]) -> None:
    """Produce one reply atomically. Only trusted peers should share this directory."""
    from tempfile import NamedTemporaryFile

    if not 0 <= index < int((folder / "ready").read_text(encoding="ascii")):
        raise ValueError("invalid index")
    payload = worker((folder / f"{index}.job").read_text(encoding="utf8"), loss)
    with NamedTemporaryFile(dir=folder, mode="w", encoding="utf8", delete=False) as f:
        f.write(payload)
    path = Path(f.name)
    try:
        (folder / f"{index}.reply").hardlink_to(path)
    finally:
        path.unlink(missing_ok=True)


def collect_batch(folder: Path, points: Sequence[Vector]) -> Vector:
    """Missing replies raise FileNotFoundError. No busy wait or hidden retries."""
    count = int((folder / "ready").read_text(encoding="ascii"))
    return gather(
        points,
        ((folder / f"{i}.reply").read_text(encoding="utf8") for i in range(count)),
    )
