"""One end-to-end run with a local audit log and portable module."""

from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from fuzzweave import Search
from fuzzweave.audit import counterexample
from fuzzweave.runs import Journal
from fuzzweave.runtime import Release, build_module
from fuzzweave.symbolic import discover

from .workers import CONSTRAINTS, train


def main(folder):
    xs = range(-5, 6)
    result = discover(
        [{"x": i} for i in xs], [i * i + 2 for i in xs], config=Search(2, 64, 50)
    )
    print(result.best.simplify().formula())
    fitted = train()
    policy = fitted.best
    witness = counterexample(policy, {"queue": (0, 200), "arrivals": (0, 80)}, (1, 12))
    if witness:
        raise ValueError(witness)
    release = Release(policy, CONSTRAINTS, (1, 12))
    store = Journal(folder / "journal.db")
    store.save(
        "candidate-1",
        {
            "release": release.to_json(),
            "config": asdict(fitted.config),
            "loss": fitted.loss,
            "history": fitted.history,
        },
    )
    release.activate(folder / "active.json")
    build_module(policy, folder / "export")
    print(release.predict({"queue": 50, "arrivals": 32}))


if __name__ == "__main__":
    with TemporaryDirectory() as d:
        main(Path(d))
