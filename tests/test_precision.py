import math
from unittest import TestCase

from fuzzweave import Axis, Model, envelope
from fuzzweave.control import PID, Plant, Scenario, plant, simulate
from fuzzweave.inference import Premise, Term, mamdani, type2


class Reference(TestCase):
    def test_settling_band(self):
        fixed = Plant((1.97,), lambda x, u: x, continuous=False)
        trace = simulate(fixed, PID(1, 0, 0), Scenario(setpoint=2))
        self.assertEqual(trace.settling, 0)

    def test_state(self):
        c = Scenario(
            dt=0.1, steps=20, setpoint=2.0, limit=1.0, delay=2, disturbance=-0.1
        )
        r = simulate(plant("thermal"), PID(2.0, 0.0, 0.0), c)
        target = [
            1
            - math.exp(-max(0, i - 2) * 0.05)
            - 0.1 * (1 - math.exp(-max(0, i - 10) * 0.05))
            for i in range(1, 21)
        ]
        for a, b in zip(target, r.outputs, strict=True):
            self.assertAlmostEqual(a, b, 6)
        self.assertAlmostEqual(r.energy, 2.0)
        self.assertAlmostEqual(r.iae, sum(2 - y for y in target) * 0.1, 6)
        self.assertAlmostEqual(r.loss, r.iae + 0.04)
        self.assertAlmostEqual(r.settling, 2.0)

    def test_mixed(self):
        m = Model(
            (
                Axis("x", (-2.0, 1.0, 3.0), ("a", "b", "c")),
                Axis("y", (2.0, 7.0), ("a", "b")),
            ),
            (-4.0, 1.0, 2.0, 7.0, 6.0, 11.0),
        )
        for x in (-2.0, -0.3, 1.0, 1.4, 3.0):
            for y in (2.0, 3.2, 6.0, 7.0):
                self.assertAlmostEqual(m(x, y), 2 * x + y - 2)
        self.assertEqual(
            envelope(m, {"x": (-5.0, 5.0), "y": (0.0, 10.0)}).evaluated, 20
        )
        self.assertEqual(m.limit("y", 2).values, (-4.0, -2.0, 2.0, 4.0, 6.0, 8.0))

    def test_shapes(self):
        self.assertAlmostEqual(Term("gaussian", (2, 3))(5), math.exp(-0.5))
        self.assertAlmostEqual(Term("bell", (1.0, 2.0, 3.0))(5), 1 / 65)
        self.assertAlmostEqual(Term("sigmoid", (1.0, 2.0))(3), 1 / (1 + math.exp(-4)))
        self.assertAlmostEqual(Term("sigmoid", (1.0, 2.0))(-1), 1 / (1 + math.exp(4)))
        self.assertAlmostEqual(Term("triangle", (2, 5, 10))(4), 2 / 3)
        self.assertAlmostEqual(Term("triangle", (2, 5, 10))(6), 4 / 5)
        p = Premise((None,))
        t = Term("triangle", (2, 5, 10))
        self.assertAlmostEqual(mamdani((0.0,), [(p, t)], (2.0, 5.0, 10.0)), 17 / 3)
        self.assertEqual(type2((0.0,), [(p, p, 7.0), (p, p, 3.0)]), (5.0, 5.0))

    def test_dynamics(self):
        expected = {
            "motor": (10.0, -4.4),
            "spring": (3.0, -1.2),
            "pendulum": (3.0, 9.81 * math.sin(2) + 3.4),
            "thermal": (1.0,),
            "tanks": (1.0, 1.0),
            "hvac": (0.0, 1.0),
            "oscillator": (3.0, -6.6),
        }
        for k, values in expected.items():
            for actual, want in zip(
                plant(k, 2.0).dynamics((2.0, 3.0), 2.0), values, strict=True
            ):
                self.assertAlmostEqual(actual, want)
        self.assertAlmostEqual(plant("battery", 2.0).step((0.4,), 2.0, 0.1)[0], 0.44)

    def test_controller(self):
        from fuzzweave.control import Plant

        correction = Model(
            (Axis("x", (0.0, 1.0), ("a", "b")), Axis("y", (0.0, 1.0), ("a", "b"))),
            (1.0,) * 4,
        )
        self.assertEqual(PID(2.0, 3.0, 4.0, correction)(2.0, 3.0, 4.0), 30.0)
        r = simulate(
            Plant((0.0,), lambda x, u: (u,), False),
            PID(0.8, 0.2, 0.1),
            Scenario(dt=0.5, steps=2, limit=3.0),
        )
        self.assertAlmostEqual(r.commands[0], 0.9)
        self.assertAlmostEqual(r.commands[1], 0.01)
        r = simulate(
            Plant((0.0,), lambda x, u: (u,), False),
            PID(1.0, 1.0, 0.0),
            Scenario(dt=1.0, steps=2, limit=1.0),
        )
        self.assertEqual(r.commands, (1.0, 0.0))
        r = simulate(
            Plant((0.0,), lambda x, u: (u,), False),
            lambda e, i, d: 2.0,
            Scenario(steps=2),
        )
        self.assertEqual(r.overshoot, 1.0)
        self.assertAlmostEqual(r.loss, 2.108)
        from random import Random

        r = simulate(
            plant("thermal"), PID(1.0, 0.0, 0.0), Scenario(noise=0.1, seed=11, steps=1)
        )
        self.assertAlmostEqual(r.commands[0], 1 - Random(11).gauss(0, 0.1))

    def test_nonuniform(self):
        from fuzzweave.inference import Sugeno

        t = Term("triangle", (0, 2, 4))
        p = Premise((t,))
        any_x = Premise((None,))
        self.assertAlmostEqual(Sugeno((p, any_x), (2, 1, 0, 1))((1.0,)), 5 / 3)
        self.assertEqual(
            mamdani((1.0,), [(p, t)], (0.0, 1.0, 2.0, 3.0, 4.0), defuzz="mom"), 2.0
        )
        t2 = Term("triangle", (0, 0, 2))
        self.assertAlmostEqual(
            mamdani(
                (1.0,),
                [(p, t), (any_x, t2)],
                (0.0, 1.0, 2.0, 3.0, 4.0),
                aggregation="prob_or",
            ),
            (1 / 6 + 0.75 + 1 + 1.5) / 2.25,
        )
