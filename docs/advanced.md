# From experiment to local deployment

All examples below run with the core wheel alone. Run Python blocks in order. Optional CMA-ES and batch fitting require NumPy. The package uses the standard library for storage, multiprocessing and bytecode compilation.

## Choose a search

Use a finite box with one interval per coordinate. Every strategy minimizes a scalar and records the best loss seen. A larger search budget can overfit a simulator. Compare several seeds on unseen scenarios before promoting a model.

```python
from fuzzweave import Search
from fuzzweave.strategies import optimize

cfg = Search(seed=3, population=32, generations=50)
result = optimize(
    lambda x: (x[0] - 0.2) ** 2 + x[1] ** 2, [(-1, 1), (-1, 1)], method="de", config=cfg
)
assert result.evaluations == 1600
assert result.loss < 0.001
```

| Method | Mechanism | Practical limit |
|---|---|---|
| random | Independent uniform points including generation one | Baseline for assessing whether selection helps |
| ep | Each parent has one child. Log-normal global and local factors adapt per-coordinate Gaussian scales. Ten random opponents determine selection, with objective ties resolved by loss | Many scales to learn, so allow enough generations |
| de | DE/rand/1/bin, scale 0.7, crossover probability 0.85, forced donor coordinate and deferred selection | Requires at least four members. Large populations leave fewer generations at fixed cost |
| cma | Full positive-weight CMA-ES with cumulative step-size adaptation and rank-one plus rank-mu updates | Install the cma extra. Quadratic state and cubic eigendecomposition. No restart or negative weights |

Internally all four operate on a unit box. Out-of-range proposals clip to the boundary, which can bias the result. CMA starts at the center with sigma 0.25 and updates from the clipped candidates. Results may vary across numerical libraries. These strategies use Search.seed, population, generations and patience. Survivors and immigrants apply only to the original evolve, minimize and fit algorithms, although Search still validates those fields. All four require population >= 4. Supply a caller-owned executor for parallel objective evaluation. Keep callbacks deterministic, avoid shared mutation and use module-level functions for process workers.

To use another strategy with a fuzzy table, decode each vector to Model(template.axes, vector), apply Constraints before scoring, and repeat that exact transformation on result.best. The new queue benchmark shows this approach.

## Trade cost against service

```python
from fuzzweave.pareto import area, nsga2

solutions = nsga2(
    lambda x: (x[0] ** 2, (1 - x[0]) ** 2),
    [(0.0, 1.0)],
    config=cfg,
    constraints=[lambda x: x[0] - 0.75],
)
feasible = [s for s in solutions if s.violation == 0]
assert feasible and area(feasible, (1.1, 1.1)) > 0
```

Return a nonempty tuple of losses to minimize. Negate a benefit to maximize it. Residuals <= 0 are feasible. The sum of positive residuals takes priority over the objectives, so normalize residuals to comparable units. If every candidate violates a constraint, the returned solutions are still infeasible. Always inspect violation before using a result.

NSGA-II performs binary tournament selection by rank and crowding, coordinate-wise blend crossover, Gaussian mutation and elitist truncation. Parent selection and replacement use nondominated sorting. It returns the unique members of the last population's first front. It keeps no historical archive and rejects scalar patience. Population sorting is quadratic. Use fronts, dominates and crowding independently for custom studies. Area computes 2D dominated hypervolume for feasible points, ignoring those beyond the reference. Fix the same worse reference for all methods. Larger area is better.

## Remove rules, then compose stages

```python
from fuzzweave import Axis, Model
from fuzzweave.sparse import Hierarchy, prune

load = Axis("load", (0, 1), ("idle", "busy"))
table = Model((load,), (0, 8))
small = prune(
    table,
    lambda p: abs(p.predict({"load": 1}) - 8),
    penalty=0.1,
    fallback=0,
    config=cfg,
).best
capacity = Model((Axis("need", (0, 8), ("low", "high")),), (1, 5))
chain = Hierarchy(("load",), (("need", small), ("workers", capacity)))
assert Hierarchy.from_json(chain.to_json()).predict({"load": 1}) == 5
assert len(small.rules) == 1
```

Sparse stores only the selected rules. Positive weights are renormalized. When none match it returns the explicit fallback and an empty trace. A rule covering an intermediate region can therefore change many predictions. In this toy example, the one remaining rule supplies 8 for any positive load. It only satisfies the supplied endpoint objective. Check intermediate values before deploying. Pruning searches a Boolean inclusion mask with a fixed conclusion per retained rule. Its reported loss includes the charge per retained rule. An empty rule set is legal.

Hierarchy evaluates named stages in declaration order. Earlier outputs and external inputs supply later axes. Forward references, cycles and name collisions are rejected. The final stage provides the answer and explain returns all traces. Sparse and hierarchical representations have their own versioned JSON formats. The exact bounds, compiler and release bundle below apply only to dense Model instances.

## Discover arithmetic

```python
from fuzzweave.symbolic import Expr, discover

rows = [{"x": i} for i in range(-5, 6)]
program = discover(rows, [r["x"] ** 2 + 2 for r in rows], config=Search(2, 64, 50)).best
restored = Expr.from_json(program.to_json())
assert restored.predict({"x": 9}) == 83
print(restored.simplify().formula())
```

The type system has real values and Boolean guards. Variables and constants are real, lt compares two reals, and if takes a guard followed by two real branches. Add, sub, mul and div accept reals. The interpreter evaluates the selected branch only. A denominator whose magnitude is at most 1e-12 returns 1 by definition. This protected arithmetic can produce spurious formulas. Test near zero and outside the observed range.

Discover uses random typed trees and same-type subtree mutations, optimizing mean squared error plus penalty times node count. Default penalty is 0.001. Set max_depth from 1 to 10. The serialized expression loader limits depth to 32. Formula is a human-readable representation, not an execution interface. Use predict and JSON for deployment. Simplification folds constant arithmetic and neutral operations. Apply it only for valid finite inputs. There is no dimensional analysis, arbitrary Python synthesis or proof of equivalence.

## Ask where a policy fails

```python
from fuzzweave.audit import (
    counterexample,
    adversary,
    slopes,
    propagate,
    paired_interval,
)

witness = counterexample(table, {"load": (0, 1)}, (0, 6))
assert witness and witness.excess == 2
assert slopes(table)["load"] == 8
assert propagate(table, {"load": 0.5}, {"load": 0.25}) == (2, 6)
bad = adversary(lambda x: table.predict(x) - 6, {"load": (0, 1)}, config=cfg)
assert bad and bad.excess > 0
assert paired_interval([2, 3], [1, 2], seed=1) == (1.0, 1.0, 1.0)
```

Counterexample uses all enclosed peaks and box corners. It returns the larger endpoint violation or None, subject to the envelope point budget and floating-point precision. Slopes reports the steepest absolute partial derivative between adjacent knots. Propagate uses a closed independent box centered on measured values. It does not estimate probabilities.

Adversary uses differential evolution to maximize a signed residual. A positive result supplies a witness, while None only means search did not find one. Its Point.output is the residual. Paired intervals return the mean reference-minus-candidate difference and percentile endpoints from resampling matched trials. Use independent trial units, not adjacent timestamps from one trajectory.

For a feedback loop use refine(train, challenge, rounds=3). Train receives the tuple of accumulated labelled Points. Challenge returns a new point with the correct target or None. The return tuple contains the model, training witnesses and any unresolved witness. Repeated points stop the loop. Reserve an independent final test set. See examples/refine.py for a complete experiment.

## Compile, activate and roll back

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from fuzzweave import Constraints
from fuzzweave.runtime import Release, build_module
from fuzzweave.runs import Journal

release = Release(table, Constraints((("load", 1),)), (0, 8))
with TemporaryDirectory() as folder:
    root = Path(folder)
    db = Journal(root / "runs.db")
    db.save("v1", {"seed": 3, "bundle": release.to_json()})
    restored_release = Release.from_json(db.load("v1")["bundle"])
    restored_release.activate(root / "active.json")
    source = build_module(table, root / "new-module")
    assert source.is_file()
```

A dense model JSON and a release JSON have separate schemas. Release validates all table conclusions against the allowed interval and rechecks constraints when loaded. Activate writes and rereads a temporary file in the target directory, then atomically replaces the active file. Retain a previous bundle to roll back by activating it again. This is local replacement with last-writer-wins behavior. Coordinate simultaneous writers separately. There is no network server, signature verification, crash-durability guarantee or automatic rollback. Use only trusted, size-limited artifacts and verify expected requirements against an independent policy before deployment.

```sh
fuzzweave build model.json new-directory
fuzzweave activate approved-release.json active.json
fuzzweave serve-once active.json '{"load":0.4}'
fuzzweave activate previous-release.json active.json
```

Build requires a new directory and writes policy.py and interpreter-specific checked-hash bytecode. The Python source exposes predict(mapping) and needs only the standard library. It performs multilinear interpolation. Small rounding differences from direct bilinear evaluation are possible. Release constraints are validated before export by the caller. The exported function contains no runtime constraint metadata. This is Python bytecode compilation, without native acceleration.

Journal stores JSON objects in local SQLite, rejects duplicate run names and opens a connection per operation. Record your config, software versions, scenario identifiers, data version, metrics and model. It does not track external datasets automatically.

## Split a batch across trusted workers

```python
from fuzzweave.runs import publish_batch, run_shard, collect_batch

with TemporaryDirectory() as folder:
    batch = Path(folder) / "generation-1"
    points = [(1.0,), (2.0,), (3.0,)]
    publish_batch(batch, points, workers=2)
    for index in (1, 0):
        run_shard(batch, index, lambda x: x[0] ** 2)
    assert collect_batch(batch, points) == (1.0, 4.0, 9.0)
```

The same calls can run in separate processes or hosts sharing a filesystem supporting atomic hard links. Publish creates a new directory and writes ready last. Assign one unique index per worker and use identical local objective code and data. Workers accept numerical data and publish a reply once. Missing replies raise FileNotFoundError. Collect checks indices and vectors before restoring original order. The underlying split, worker and gather functions can also exchange JSON strings through another transport. This is a data exchange protocol with manual scheduling. It supplies no remote execution service, authentication, leases or timeout recovery. Only local processes were tested.
