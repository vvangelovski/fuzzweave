# Release map for 0.2.0a1

This release implements the six groups in the original proposal as the following thirty testable milestones. It remains a standalone Python library. Each algorithm has a scoped contract. No deployment, service or public repository is required.

| ID | Capability | Entry point and acceptance evidence |
|---|---|---|
| M1 | Shared bounded search | strategies.optimize returns the existing Result and respects generation budgets |
| M2 | Self-adaptive mutation | ep evolves per-coordinate log-normal scales |
| M3 | Evolutionary programming survival | Parent and child tournament ranking, reproducible with a thread pool |
| M4 | Differential evolution | de uses distinct donors and deferred replacement, measured on synthetic and queue tasks |
| M5 | Full covariance adaptation | cma uses NumPy with positive weights. Tests check seeded replay |
| M6 | Feasibility-first comparison | pareto.dominates prioritizes aggregate violation |
| M7 | Pareto layers | fronts preserves ties, with tests for equivalent points |
| M8 | Diversity preservation | crowding normalizes distances and handles constant objectives |
| M9 | NSGA-II | nsga2 returns a unique first front and reports infeasibility |
| M10 | Front comparison | area computes 2D hypervolume, compared with DEAP |
| M11 | Sparse rule storage | sparse.Sparse omits unused combinations with explicit fallback |
| M12 | Sparse explanations | Normalized positive weights and empty traces on uncovered points |
| M13 | Evolving rule structure | prune mutates rule presence with a size penalty |
| M14 | Hierarchical inference | Hierarchy validates ordered dependencies and exposes intermediate decisions |
| M15 | Model interchange | Sparse and mixed hierarchies round-trip through versioned JSON |
| M16 | Typed expression trees | symbolic.Expr validates operator arity and guard types |
| M17 | Bounded interpretation | Protected division and branch selection without executing arbitrary code |
| M18 | Genetic programming | discover grows and mutates same-type subtrees within a depth limit |
| M19 | Symbolic regression | Scalar MSE and size penalty, measured over 80 fits |
| M20 | Expression portability | JSON, formula inspection and constant folding |
| M21 | Counterexample search | audit.counterexample returns a concrete box-extremum witness |
| M22 | Input uncertainty | propagate and slopes bound changes on dense models |
| M23 | Adversarial scenarios | adversary seeks positive violations with DE |
| M24 | Paired uncertainty | paired_interval resamples trial-level differences |
| M25 | Witness-driven retraining | refine limits rounds and reports unresolved witnesses |
| M26 | Portable inference | runtime.export_python emits standalone source, checked against scalar inference |
| M27 | Compilation | build_module generates source and checked-hash Python bytecode |
| M28 | Distributed batch exchange | runs.publish_batch, run_shard and collect_batch exchange indexed JSON through shared storage |
| M29 | Experiment management | Journal persists JSON runs under unique names in local SQLite |
| M30 | Local release control | Release validates constraints and ranges. CLI activation and rollback tested via replacement |

## Scope of verification

Run the unit suite and examples using the [verification guide](verification.md). Follow [advanced usage](advanced.md) for all new APIs and [the experiments](v2-benchmarks.md) for comparison details. Local process tests exercise file handoff, duplicate replies and missing replies. Network partitions and remote filesystem semantics have not been tested. The policy exporter targets dense tables, not arbitrary trees or mixed hierarchies. The expression grammar supports numeric and Boolean types, with no physical units. Production suitability requires an external evaluation in the target environment.
