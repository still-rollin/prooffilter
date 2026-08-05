# Archive — superseded material kept for provenance

Nothing here is used by the current pipeline. These directories were slated for
deletion during the 2026-08 cleanup and are parked here instead so history stays
inspectable. Safe to delete wholesale once the paper is finalized.

| Directory | What it was | Superseded by |
|-----------|-------------|---------------|
| `src/` | Old package layout (core/data/evaluation/models/training) | `prooffilter/`, `evals/`, `training/` |
| `checkpoints/` | Early training checkpoints (epoch dumps, gatekeeper era) | `models/` |
| `verification/` | Old resource/metric check scripts | `evals/` |
| `verification_benchmark/`, `verification_lite/`, `verification_no_mathlib/`, `verification_realistic/`, `verification_temp/` | One-off Lean test envs (near-duplicates of `envs/*`) | `envs/` |
| `structural_data_lib/`, `algebra_subset/`, `AlgebraOnly/` | Lean tracing projects for dataset generation (duplicates of / merged into `envs/*`) | `envs/` |
| `raid/` | Early proof search / mutation prototypes | `evals/prover_loop_*` |
| `utils/` | LeanDojo debugging helpers | — |

See also: `deprecated_simulations/` (scripts with hard-coded results — do not cite)
and `legacy/` (old prototypes that still run but are unmaintained).
