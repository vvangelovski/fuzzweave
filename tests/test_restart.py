from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from fuzzweave import Search, minimize
from fuzzweave.recovery import Queue, resume


class Recovery(TestCase):
    def test_lease(self):
        with (
            TemporaryDirectory() as folder,
            patch("fuzzweave.recovery.time.time") as clock,
        ):
            clock.return_value = 5
            p = Path(folder) / "queue.db"
            q = Queue(p)
            with self.assertRaises(ValueError):
                q.submit("run", [])
            q.submit("run", [(1.0,)])
            q.submit("run", [(1.0,)])
            with self.assertRaises(ValueError):
                q.submit("run", [(2.0,)])
            with self.assertRaises(ValueError):
                q.claim("run", seconds=0)
            old = q.claim("run", seconds=1)
            self.assertIsNone(q.claim("run"))
            clock.return_value = 6
            new = Queue(p).claim("run")
            self.assertEqual(new.attempt, 2)
            with self.assertRaises(ValueError):
                q.finish(old, 2.0)
            with self.assertRaises(LookupError):
                q.results("run")
            q.finish(new, 3.0)
            with self.assertRaises(ValueError):
                q.finish(new, 4.0)
            self.assertEqual(q.results("run"), (3.0,))

    def test_concurrent(self):
        with TemporaryDirectory() as folder:
            q = Queue(Path(folder) / "queue.db")
            q.submit("test", [(i,) for i in range(30)])

            def consume(_):
                while job := q.claim("test"):
                    q.finish(job, job.point[0] ** 2)

            with ThreadPoolExecutor(4) as pool:
                list(pool.map(consume, range(4)))
            self.assertEqual(q.results("test"), tuple(i * i for i in range(30)))

    def test_replay(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "runs.db"
            cfg = Search(1, 12, 5)
            bounds = [(-1, 1)]
            count = 0

            def objective(x):
                nonlocal count
                count += 1
                if count == 18:
                    raise InterruptedError()
                return sum(x)

            with self.assertRaises(InterruptedError):
                resume(path, "r", objective, bounds, config=cfg)
            actual = resume(path, "r", objective, bounds, config=cfg)
            self.assertEqual(count, 61)
            self.assertEqual(actual, minimize(sum, bounds, config=cfg))
            with self.assertRaises(ValueError):
                resume(path, "r", objective, [(1, 2)], config=cfg)
