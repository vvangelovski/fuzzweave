"""Recoverable numeric evaluation queue on a local SQLite database."""

import json
import sqlite3
import time
from collections.abc import Callable, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from .core import _name, _number
from .search import Result, Search, Vector, minimize
from .strategies import Bounds, box


@dataclass(frozen=True)
class Job:
    run: str
    index: int
    attempt: int
    point: Vector


class Queue:
    def __init__(self, path: Path):
        self.path = path
        with closing(sqlite3.connect(path)) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS jobs (run TEXT,idx INTEGER,point TEXT,attempt INTEGER DEFAULT 0,until REAL DEFAULT 0,score REAL,PRIMARY KEY(run,idx))"
            )

    def submit(self, run: str, points: Sequence[Vector]) -> None:
        if not points:
            raise ValueError("empty batch")
        batch = [json.dumps(tuple(map(_number, p))) for p in points]
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            old = [
                r[0]
                for r in db.execute(
                    "SELECT point FROM jobs WHERE run=? ORDER BY idx", (_name(run),)
                )
            ]
            if old and old != batch:
                raise ValueError("checkpoint mismatch")
            if not old:
                db.executemany(
                    "INSERT INTO jobs(run,idx,point) VALUES (?,?,?)",
                    ((run, i, p) for i, p in enumerate(batch)),
                )

    def claim(self, run: str, *, seconds: float = 60.0) -> Job | None:
        if _number(seconds) <= 0:
            raise ValueError("positive lease required")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            now = time.time()
            r = db.execute(
                "SELECT idx,attempt,point FROM jobs WHERE run=? AND score IS NULL AND until<=? ORDER BY idx LIMIT 1",
                (run, now),
            ).fetchone()
            if not r:
                return None
            db.execute(
                "UPDATE jobs SET attempt=attempt+1,until=? WHERE run=? AND idx=?",
                (now + seconds, run, r[0]),
            )
            return Job(run, r[0], r[1] + 1, tuple(json.loads(r[2])))

    def finish(self, job: Job, value: float) -> None:
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            cur = db.execute(
                "UPDATE jobs SET score=? WHERE run=? AND idx=? AND attempt=? AND until>? AND score IS NULL AND point=?",
                (
                    _number(value),
                    job.run,
                    job.index,
                    job.attempt,
                    time.time(),
                    json.dumps(job.point),
                ),
            )
            if cur.rowcount != 1:
                raise ValueError("expired, duplicate or invalid lease")

    def results(self, run: str) -> Vector:
        with closing(sqlite3.connect(self.path)) as db:
            scores = tuple(
                r[0]
                for r in db.execute(
                    "SELECT score FROM jobs WHERE run=? ORDER BY idx", (run,)
                )
            )
        if not scores or None in scores:
            raise LookupError("unfinished batch")
        return scores


def resume(
    path: Path,
    run: str,
    loss: Callable[[Vector], float],
    bounds: Bounds,
    *,
    config: Search,
) -> Result[Vector]:
    """Replay deterministic proposals and skip already committed calls."""
    from dataclasses import asdict

    limits = box(bounds)
    spec = json.dumps([limits, asdict(config)])
    with closing(sqlite3.connect(path)) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS specs(run TEXT PRIMARY KEY, spec TEXT NOT NULL)"
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS scores(run TEXT,idx INTEGER,x TEXT,y REAL,PRIMARY KEY(run,idx))"
        )
        db.execute("INSERT OR IGNORE INTO specs VALUES (?,?)", (_name(run), spec))
        db.commit()
        if (
            db.execute("SELECT spec FROM specs WHERE run=?", (run,)).fetchone()[0]
            != spec
        ):
            raise ValueError("configuration changed")
        i = 0

        def replay(x: Vector) -> float:
            nonlocal i
            i += 1
            payload = json.dumps(x)
            row = db.execute(
                "SELECT x,y FROM scores WHERE run=? AND idx=?", (run, i)
            ).fetchone()
            if row:
                if row[0] != payload:
                    raise ValueError("proposal changed")
                return float(row[1])
            y = _number(loss(x))
            with db:
                db.execute("INSERT INTO scores VALUES (?,?,?,?)", (run, i, payload, y))
            return y

        return minimize(replay, limits, config=config)
