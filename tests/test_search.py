import json
import math
import multiprocessing
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from fuzzweave import Constraints, Report, Search, evaluate, evolve, fit, minimize

from .test_core import M


def sphere(x):
    return sum(v * v for v in x)


def loss(model):
    return (model(1, 2) - 2) ** 2


class Evolution(TestCase):
    def test_box(self):
        cfg = Search(seed=909, population=48, generations=40)
        r = minimize(sphere, [(-4.0, 4.0)] * 4, config=cfg)
        self.assertLess(r.loss, 0.005)
        self.assertEqual(r.loss, sphere(r.best))
        self.assertEqual(r.evaluations, 1920)
        self.assertEqual(tuple(sorted(r.history, reverse=True)), r.history)
        self.assertEqual(r, minimize(sphere, [(-4.0, 4.0)] * 4, config=cfg))

    def test_seed(self):
        a = minimize(sphere, [(-1.0, 1.0)], config=Search(1, generations=1))
        b = minimize(sphere, [(-1.0, 1.0)], config=Search(2, generations=1))
        self.assertNotEqual(a.best, b.best)

    def test_discrete(self):
        cfg = Search(10, population=12, survivors=2, generations=12, immigrants=0)
        r = evolve(
            lambda x: abs(10 - len(x)),
            create=lambda rng: "",
            mutate=lambda p, rng: p + "x",
            config=cfg,
        )
        self.assertEqual(r.best, "x" * 10)

    def test_early_stop(self):
        cfg = Search(42, patience=3)
        r = minimize(sphere, [(-1.0, 1.0)], config=cfg, initial=[(0.0,)])
        self.assertEqual(r.history, (0.0,) * 4)
        self.assertEqual(r.evaluations, 128)

    def test_invalid_search(self):
        for args in [
            {"population": 0},
            {"survivors": 33},
            {"survivors": 0},
            {"immigrants": -1},
            {"immigrants": 33},
            {"generations": 0},
            {"patience": 0},
        ]:
            with self.assertRaises(ValueError):
                Search(42, **args)
        with self.assertRaises(TypeError):
            Search(True)

    def test_invalid_domain(self):
        for bounds in [[], [(1, 1)], [(2, 1)], [(0, math.inf)], [(-1e308, 1e308)]]:
            with self.assertRaises(ValueError):
                minimize(sphere, bounds, config=Search(1))
        for seeds in [[(2,)], [(0.1, 0.2)], [(0,)] * 33]:
            with self.assertRaises(ValueError):
                minimize(sphere, [(0, 1)], initial=seeds, config=Search(1))

    def test_objective_failure(self):
        for value in (math.inf, math.nan):
            with self.assertRaises(ValueError):
                minimize(lambda v, value=value: value, [(0, 1)], config=Search(1))
        with self.assertRaises(ZeroDivisionError):
            minimize(lambda v: 1 / 0, [(0, 1)], config=Search(0))

    def test_executors(self):
        cfg = Search(19, generations=5)
        kw = {
            "bounds": (0.0, 16.0),
            "config": cfg,
            "constraints": Constraints((("x", 1),), (("y", 1.0),)),
        }
        r = fit(M, loss, **kw)
        self.assertLessEqual(r.loss, loss(kw["constraints"].apply(M)))
        self.assertEqual(r.loss, loss(r.best))
        with (
            ThreadPoolExecutor(3) as threads,
            ProcessPoolExecutor(
                2, mp_context=multiprocessing.get_context("spawn")
            ) as processes,
        ):
            for pool in [threads, processes]:
                self.assertEqual(r, fit(M, loss, executor=pool, **kw))
                self.assertEqual(
                    minimize(sphere, [(-1.0, 1.0)] * 3, config=cfg),
                    minimize(sphere, [(-1.0, 1.0)] * 3, config=cfg, executor=pool),
                )
                self.assertEqual(pool.submit(sphere, (1.0,)).result(), 1.0)

    def test_ties(self):
        r = minimize(
            lambda x: 0.0, [(0, 1)], initial=[(0.3,), (0.1,)], config=Search(1)
        )
        self.assertEqual(r.best, (0.3,))


class Reports(TestCase):
    def test_named(self):
        cases = {"a": 1, "b": 4}
        p = evaluate(2, cases, lambda x, y: x * y)
        self.assertEqual(p.mean, 5)
        self.assertEqual(p.worst, ("b", 8))
        self.assertEqual(p.risk(0.25), 5.75)
        self.assertEqual(
            p.improvement_over(Report((("b", 9), ("a", 4)))).losses,
            (("a", 2), ("b", 1)),
        )

    def test_report_validation(self):
        for losses in [(), (("a", math.nan),), (("a", 3), ("a", 2))]:
            with self.assertRaises(ValueError):
                Report(losses)
        p = Report((("x", 5),))
        with self.assertRaises(ValueError):
            p.risk(1.1)
        with self.assertRaises(ValueError):
            p.improvement_over(Report((("y", 5),)))


class Cli(TestCase):
    def test_actions(self):
        with TemporaryDirectory() as path:
            file = Path(path) / "m.json"
            file.write_text(M.to_json())

            def command(action, *args):
                return subprocess.run(
                    [sys.executable, "-m", "fuzzweave", action, str(file), *args],
                    text=True,
                    capture_output=True,
                    check=False,
                )

            self.assertEqual(json.loads(command("inspect").stdout)["rules"], 6)
            inputs = '{"x":1,"y":2.5}'
            self.assertEqual(json.loads(command("predict", inputs).stdout), 10.5)
            self.assertEqual(
                json.loads(command("explain", inputs).stdout)["output"], 10.5
            )
            self.assertEqual(
                json.loads(command("range", '{"x":[0,2],"y":[1,4]}').stdout)["maximum"][
                    "output"
                ],
                15.0,
            )
            for args in [
                ("predict", "{}"),
                ("inspect", "[]"),
                ("range",),
                ("predict", "null"),
                ("explain", '{"x":1,"x":0}'),
            ]:
                r = command(*args)
                self.assertEqual(r.returncode, 2)
                self.assertNotIn("Traceback", r.stderr)
