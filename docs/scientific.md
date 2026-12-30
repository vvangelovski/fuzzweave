# Scientific workflows in Fuzzweave 0.3

Start with the [wheel installation](../README.md). Run examples from the unpacked source directory with the wheel installed. The core runs offline. Add NumPy for array fitting, active covariance search and surrogate optimization. SymPy is used only for symbolic export. Install both with the local wheel's `[scientific]` extra. The optional Rust module is a separate binary.

## Tune once and measure under shift

Run `python -m examples.thermal` for a fixed versus tuned PID comparison. Here is a smaller experiment with a different test condition.

```python
from fuzzweave import Search
from fuzzweave.control import Scenario, plant, simulate, tune

cases = {
    "base": (plant("thermal"), Scenario()),
    "lag": (plant("thermal", 0.8), Scenario(delay=2)),
}
controller, search = tune(cases, Search(9, 12, 8))
assert search.evaluations == 96
test = simulate(
    plant("thermal", 1.1),
    controller,
    Scenario(delay=3, disturbance=-0.15, noise=0.03, seed=48),
)
print(test.iae, test.energy, test.overshoot, test.settling)
```

Training minimizes worst-case integrated absolute error plus 0.02 times integrated squared command plus twice the maximum directional overshoot. Settling reports the end of the last out-of-band sample, using 2% of max(1, absolute setpoint). A result at the horizon means settling was unconfirmed. Noise affects the measured error. Tracking metrics use the true first state. Delay counts samples. Disturbance enters after command saturation halfway through the run.

For a custom continuous plant supply `Plant(initial, dynamics)`. Return the state derivative as a tuple from `dynamics(state, input)`. For a discrete plant set `continuous=False` and return the next state. Halve the integration step and adjust sample delays and horizon to check convergence. Built-ins are normalized thermal, motor, spring, pendulum, tanks, battery, HVAC (`hvac`) and oscillator examples. They carry no hardware calibration. Identification assumes a stable first-order zero-offset plant and aligned arrays with one more output than input. Excite the plant sufficiently for full rank.

A correction table takes error and its derivative in that order. Pass it as `correction=` to tune a hybrid or also set `fuzzy_only=True` to disable PID gains. Compare against fixed and tuned PID on untouched scenarios before adopting the extra parameters. Keep real actuators disconnected.

## Choose an inference model

The dense [Model](../README.md) supports exact axis bounds, JSON and deployment. Use Mamdani for linguistic output sets, Sugeno for local linear regression and interval firing strengths when only bounds on rule activation are known.

```python
from fuzzweave.inference import Term, Premise, mamdani, Sugeno, type2

low = Term("triangle", (-1, 0, 1))
high = Term("triangle", (0, 1, 2))
a, b = Premise((low,)), Premise((high,))
grid = tuple(i / 100 for i in range(-100, 201))
value = mamdani((0.5,), [(a, low), (b, high)], grid)
assert abs(value - 0.5) < 1e-10
assert type2((0.5,), [(a, a, 0.0), (b, b, 1.0)]) == (0.5, 0.5)
fit = Sugeno.fit(
    (a, b), [(0.0,), (0.25,), (0.5,), (0.75,), (1.0,)], (0.0, 0.5, 1.0, 1.5, 2.0)
)
assert abs(fit((0.4,)) - 0.8) < 1e-9
```

Term parameters are ordered triangle vertices, trapezoid vertices, Gaussian center and width, sigmoid midpoint and slope, or bell center, width and exponent. A premise uses one term per feature. Use None as a wildcard. Choose product or min for conjunction. Mamdani uses min or product implication, max or prob_or aggregation and centroid or mom defuzzification. Refine the output grid until the answer stabilizes. No firing requires an explicit handling policy. Sugeno solves ordinary least squares over normalized firing weights and local affine terms. Check for rank deficiency and extrapolation.

For type2 supply lower premise, upper premise and a constant per rule. Endpoints assume independent firing intervals. The interval is not a statistical confidence interval. Use induce for maximum-membership grouping and inspect_rules for duplicates, conflicts and holes at supplied points. Sampled coverage cannot establish global coverage.

## Optimize a bounded objective

```python
from fuzzweave.adaptive import adaptive
from fuzzweave.many import directions, many

trace = []
result = adaptive(
    lambda x: (x[0] - 0.3) ** 2,
    [(0.0, 1.0)],
    method="shade",
    config=Search(7, 16, 20),
    trace=trace,
)
assert result.evaluations == 320 and len(trace) == 19
refs = directions(3, 3)
front = many(
    lambda x: (x[0], 1 - x[0], x[1]),
    [(0.0, 1.0)] * 2,
    method="nsga3",
    references=refs,
    config=Search(8, len(refs), 10),
)
assert front
```

All objectives are minimized. Search arguments are seed, population and generations including initialization. Patience can shorten the budget. JADE smooths successful parameters. SHADE samples a history weighted by improvement. Active covariance uses reflection and restarts after ten stale active updates or a tiny step. The portfolio chooses one arm per generation using an exploration bonus. These are implementation variants. For three or more costs, NSGA-III uses range normalization and reference niches. MOEA/D uses neighborhood decomposition. Match the population to the reference count. Try several seeds and retain every outcome.

## Select a physically consistent equation

```python
from fuzzweave.science import M, S, equations

rows = [
    {"speed": float(v), "time": float(t)} for v, t in [(1, 2), (3, 1), (4, 2), (2, 5)]
]
models = equations(
    rows,
    (2.0, 3.0, 8.0, 10.0),
    units={"speed": M / S, "time": S},
    output=M,
    validation=[({"speed": 3.0, "time": 4.0}, 12.0)],
    config=Search(4, 12, 5),
)
best = min(models, key=lambda m: m.scores[-1])
assert abs(best.predict({"speed": 5.0, "time": 6.0}) - 30) < 1e-8
```

Use consistent SI values. Seven exponents track dimensions, without scale conversions or offsets. The candidate library limits monomial degree to 1–4 and adds eligible ratios. The search evolves term subsets by training error, then retains nondominated candidates over training MSE, tree size, coefficient norm and validation MSE. Norm depends on scale and is only a stability proxy. Reserve a third split for final testing. Protected division returns one near zero, so exclude physically undefined inputs. Inspect symbolic expressions via `sympy_cse(tree)` and compare with direct evaluation in the intended domain.

## Spend an experiment budget

```python
from fuzzweave.design import informative, invariants, surrogate

pool = [(0.0,), (0.5,), (1.0,)]
assert informative(pool, [lambda p: p[0], lambda p: p[0] ** 2]) == (0.5,)


def objective(p):
    return (p[0] - 0.25) ** 2


assert invariants(objective, pool, {"flip": lambda p: (-p[0],)})["flip"] is not None
history = surrogate(objective, [(0.0, 1.0)], budget=10, seed=3)
assert len(history) == 10
```

Choose informative for maximum committee disagreement, d_optimal for greedy feature diversity with ridge regularization and surrogate for expensive scalar measurements. The RBF surrogate searches an acquisition function with differential evolution. Count actual measurements separately from acquisition evaluations. For cheap functions its overhead can dominate. The experiment helper compares committee members with observed errors. Reserve independent data for validation. A symmetry with no witness remains unrefuted.

## Restart and deploy

```python
from tempfile import TemporaryDirectory
from pathlib import Path
from fuzzweave.recovery import resume
from fuzzweave import Axis, Model
from fuzzweave.portable import export

with TemporaryDirectory() as folder:
    path = Path(folder) / "runs.db"

    def run():
        return resume(
            path, "quadratic-v1", objective, [(0.0, 1.0)], config=Search(3, 12, 4)
        )

    assert run() == run()
table = Model((Axis("x", (0.0, 1.0), ("low", "high")),), (2.0, 5.0))
assert "fw_predict" in export(table, target="c", precision=64)
```

Use a unique run name per objective, data revision and environment. Recovery replays deterministic minimize proposals with saved scores. Use one coordinator. Queue supports separate trusted workers on a local SQLite file. Submit a fixed batch, claim a timed lease, finish it before expiry and read results in submission order. Reclaimed work may run twice. Keep external operations idempotent. Never share leases over an unreliable network filesystem.

For NumPy batch evaluation pass rows by features and candidate tables by flattened consequents to fast.population. The output shape is candidates by rows. Chunking limits intermediate allocations. fast.compile_expression builds Python closures. fast.native requires the matching fuzzweave_native wheel and two axes. Use the standard ABI for python3.15 and cp315t for python3.15t. These Linux x86-64 binaries were exercised only on the build host.

Export dense tables with up to twelve axes. C11 uses fw_predict, Rust uses predict and Python uses double precision. Supply finite values in axis order, validate float32 knot spacing and check against application tolerances. Cost grows exponentially with axis count. Generated inference excludes the training system and explanation machinery. See [measurements and limits](M31-M60.md).
