import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from fuzzweave import Constraints
from fuzzweave.runs import collect_batch, publish_batch, run_shard
from fuzzweave.runtime import Release
from fuzzweave.sparse import Hierarchy, Sparse

from .test_core import M
from .test_v2 import loss


class Operations(TestCase):
    def test_workers(self):
        with TemporaryDirectory() as d:
            batch = Path(d) / "work"
            points = [(float(i),) for i in range(31)]
            publish_batch(batch, points, 3)
            with self.assertRaises(FileNotFoundError):
                collect_batch(batch, points)
            with ProcessPoolExecutor(3, mp_context=get_context("spawn")) as executor:
                tasks = [executor.submit(run_shard, batch, i, loss) for i in range(3)]
                for t in tasks:
                    t.result()
            self.assertEqual(collect_batch(batch, points), tuple(map(loss, points)))
            with self.assertRaises(FileExistsError):
                run_shard(batch, 0, loss)

    def test_build_and_rollback(self):
        with TemporaryDirectory() as d:
            root = Path(d)

            def cli(*args):
                return subprocess.check_output(
                    [sys.executable, "-m", "fuzzweave", *args], text=True
                )

            model = root / "model.json"
            model.write_text(M.to_json())
            cli("build", model, root / "out")
            self.assertTrue(list((root / "out").rglob("*.pyc")))
            active = root / "active.json"
            for policy in (M, type(M)(M.axes, (1.0,) * 6), M):
                model.write_text(Release(policy, Constraints(), (0, 15)).to_json())
                cli("activate", model, active)
                self.assertEqual(
                    float(cli("serve-once", active, '{"x":1,"y":2.5}')), policy(1, 2.5)
                )

    def test_hierarchy_format(self):
        h = Hierarchy(
            ("x", "y"), (("score", M), ("score2", Sparse(M.axes, M.rules, 0.0)))
        )
        self.assertEqual(Hierarchy.from_json(h.to_json()), h)

    def test_refinement(self):
        from fuzzweave import Point
        from fuzzweave.audit import refine

        witness = Point((("x", 1.0),), 1.0)
        self.assertEqual(
            refine(len, lambda n: None if n else witness), (1, (witness,), None)
        )
        self.assertEqual(refine(len, lambda n: witness), (1, (witness,), witness))
        self.assertEqual(refine(len, lambda n: witness, rounds=0), (0, (), witness))
