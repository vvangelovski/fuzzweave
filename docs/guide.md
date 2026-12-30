# API and engineering guide

## Constructing a model

Each Axis takes a name, strictly increasing finite peak locations in physical units, and one unique label per peak. A peak has membership 1 in its own label. Between two adjacent peaks the weights interpolate linearly and sum to 1. Inputs outside the outer peaks saturate. Pass finite Python integers or floats. Booleans, NaNs and infinities are rejected. If readings outside a physical range indicate a failed sensor, detect that before calling the policy.

A Rule contains a tuple of labels in axis order and one finite numeric conclusion. A Model requires at least one axis, unique axis names, and a conclusion for every combination. Model.from_rules accepts any order and rejects duplicates, holes and unknown labels. Model(axes, values) accepts a flat dense table in Cartesian order with the final axis varying fastest. Model.rules reconstructs that order. Constructor sequences are copied to tuples. Model, Axis and Rule are frozen and hashable.

A zero-order Sugeno decision multiplies the active label weights for each rule and sums their weighted conclusions. This partition covers the whole finite input domain. Total weight is 1 up to floating point rounding. Outputs lie within the table's range to numerical precision. Two inputs use a direct bilinear implementation. More inputs require up to 2^d active corners and the table stores the product of label counts. Favor small, independently testable policies. Dense high-dimensional rule tables quickly become impractical.

- Call `model(q, r)` in declared order, or `model.predict({"queue": q, "rate": r})` for exact named input matching.
- `model.explain(mapping)` returns an Explanation with the output and all positive-weight matches. Each Match exposes its rule, weight and contribution.
- `model.to_json()` writes the format identifier fuzzweave/1, the ordered axes and all values. `Model.from_json(text)` rejects duplicate object keys, unknown fields, invalid shapes, non-finite constants and unsupported format identifiers. Only numerical rule tables are serialized. Keep constraints, units, scenario definitions and training records separately. Recheck constraints on load. Apply input size limits before parsing untrusted files.

## Bounding behavior

`model.monotone(axis, increasing=True)` checks every adjacent knot pair along that axis. Because each segment is linear and interpolation in the remaining coordinates is a convex combination, this certifies the direction on the entire surface. Set increasing=False for a nonincreasing requirement.

`model.influence(axis)` computes the largest range of outputs along any grid line for that input. At fixed other inputs, changing the selected coordinate changes the result by a weighted sum of corresponding line differences. No weighted sum exceeds the largest line range. Its endpoint witnesses are attainable at grid knots. This is a global range bound, not a derivative.

`model.limit(axis, cap)` returns a new table. It first clips each line around its first value within plus or minus the cap, then trims values above the resulting minimum plus the cap. This favors the first knot and lower values when a line has extrema on both sides. This procedure is directional. It performs no least-squares projection. Use the low-forecast endpoint as the anchor for a nonincreasing irrigation table.

`Constraints(directions=(("queue", 1),), caps=(("rate", 4),))` packages requirements. Each direction is +1 or -1. Apply uses running maxima or minima along the specified axes in order, then applies caps in order. Check validates the result, with relative tolerance 1e-12 and absolute tolerance 1e-14 on cap comparisons. Calling check directly raises ValueError on a violation and returns None on success. Always check the final model. The bound does not cover feedback loops, many simultaneous sensor errors, or downstream rounding.

`envelope(model, box, max_points=100000)` accepts one finite closed interval per input. It visits the endpoints and enclosed peaks on each axis. Within each resulting rectangle the model is linear in each coordinate individually, so extrema occur at vertices. It returns both witnesses as Point objects and the number evaluated. A degenerate interval fixes that input. The method rejects a grid beyond the specified point budget. Boxes assume independent possible ranges and may include infeasible combinations. All calculations use binary64 arithmetic. Avoid extreme magnitudes where overflow or cancellation can dominate.

## Optimization

`Search(seed, population=32, generations=30, survivors=8, immigrants=3, patience=None)` is immutable. The initial generation counts toward the budget. Choose survivors and immigrants explicitly for small populations. With patience set, the search stops after that many consecutive generations without strict improvement. Result holds best, loss, history, evaluations and config. History is best-so-far training loss. It does not describe test performance.

`evolve(objective, create=..., mutate=..., config=..., initial=(), executor=None)` minimizes one finite scalar. Create accepts a local random.Random and returns an immutable candidate. Mutate accepts a parent and that generator. It must leave the parent untouched. Optional initial candidates occupy the first slots. Each later generation fills the immigrant slots from scratch, then mutates parents drawn uniformly from the elite. Elite survivors compete with the new batch. Earlier candidates win ties. Duplicate evaluations count. Use tuples, frozen objects or other immutable candidates. The library cannot prevent a callback from mutating a custom object.

`minimize(objective, bounds, config=..., initial=..., executor=...)` uses a bounded vector of real numbers. Each coordinate interval has positive finite width. A child selects one coordinate and includes each other coordinate with probability 1/d. A common Gaussian scale is chosen uniformly from 1.5%, 6% or 20% of each coordinate's width. Coordinates clip at the bounds. Random immigrants are uniform within the box.

`fit(template, loss, bounds=(lo, hi), config=..., constraints=..., executor=...)` evolves all rule conclusions on a fixed grid. The supplied template must fit the output bounds. Its repaired version competes in generation one. Every scored candidate passes the same repair. To learn knots too, decode an explicit vector as shown in examples/irrigation.py. Keep independent held-out worlds for evaluation.

All proposal randomness stays on the calling thread. Executors evaluate batches in deterministic input order. The caller owns the executor. Results are reproducible with the same implementation, random seed, Python environment, deterministic callbacks and data. Process workers require picklable objectives and candidates. Use a module-level function and a main guard. Avoid sending a large training matrix for each process task. For small objectives use serial execution. Test the actual workload on free-threaded Python before choosing threads.

## Scenario reports and arrays

`evaluate(model, cases, loss)` takes a mapping from scenario name to payload. It calls loss(model, payload) for each scenario. Report.mean gives scenarios equal weight. Report.worst returns a name and loss. Risk is (1 − weight) × mean + weight × worst. Weight must lie in [0, 1]. Improvement over a reference returns paired reference loss minus current loss by name. Positive differences favor the current model. For this difference report use the individual entries, since the usual worst property always returns the largest number.

For NumPy use `from fuzzweave.batch import predict_many, prepare, squared_error`. Rows have shape (n, d) in axis order. Pass a real numeric array. The optional module converts to float64. A mixed-type list may already have been coerced by NumPy. Prepare returns a plan bound to the exact axes. Reuse it with new tables via plan(model). It stores one float64 weight and one integer index per row per active corner including zero weights. The default budget is eight million entries, about 128 MB for the two arrays on 64-bit hosts plus working memory. Split larger datasets into blocks. A plan is local working memory, not a portable model file.

`squared_error(model, rows, targets, weights=None)` snapshots rows, targets and optional nonnegative weights. It returns a callable suitable for fit. Each target corresponds to one row and total weight must be positive. The result is a weighted mean squared error. Keep target scaling reasonable to avoid overflow when squaring.

## Command line

The four inspection commands below read a saved model without changing it. The separate build and activate commands write local files. Invalid inputs exit with status 2.

```sh
fuzzweave inspect model.json
fuzzweave predict model.json '{"queue":50,"rate":30}'
fuzzweave explain model.json '{"queue":50,"rate":30}'
fuzzweave range model.json '{"queue":[50,50],"rate":[0,60]}'
```
