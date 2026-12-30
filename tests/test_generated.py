"""Optional deterministic generated tests. The core suite needs only unittest."""

from importlib.util import find_spec
from unittest import TestCase

from fuzzweave import Model
from fuzzweave.pareto import Solution, dominates, fronts

from .test_core import X, Y

if find_spec("hypothesis"):
    from hypothesis import given, settings
    from hypothesis import strategies as st

    number = st.floats(-100, 100)

    class Generated(TestCase):
        @settings(derandomize=True, deadline=None, max_examples=300)
        @given(st.lists(number, min_size=6, max_size=6), number, number, number)
        def test_dense(self, v, x, y, z):
            m = Model((X, Y), tuple(v))
            self.assertEqual(Model.from_json(m.to_json())(x, y), m(x, y))
            self.assertLessEqual(abs(m(x, y) - m(z, y)), m.influence("x") + 1e-10)
            self.assertLessEqual(min(v) - 1e-10, m(x, y))
            self.assertLessEqual(m(x, y), max(v) + 1e-10)

        @settings(derandomize=True, deadline=None, max_examples=200)
        @given(
            st.lists(
                st.tuples(st.integers(-4, 4), st.integers(-4, 4)),
                min_size=1,
                max_size=40,
            )
        )
        def test_front(self, points):
            rows = [Solution((i,), p, 0) for i, p in enumerate(points)]
            self.assertEqual(
                fronts(rows)[0],
                tuple(x for x in rows if not any(dominates(y, x) for y in rows)),
            )
