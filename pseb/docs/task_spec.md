# PSEB-doable: task spec (no re-trace)

Adaptation of the T1-T8 to what `mathlib_massive_all.json`
actually contains: `statement`, `proof_steps[]` with `state_before`,
`tactic`, `state_after`, plus `theorem_name` and `file_path`. No Lean
kernel, no LeanDojo re-trace. Every label source is stated; weak/silver
labels are marked as such.

## Shared conventions

- Query/candidate text uses the **ASCII view** (`pseb_normalize.ascii_view`):
  canonical, tokenizer-friendly.
- Splits: `file_split` (seed 0) from `pseb_splits.py`. Queries come from the
  **test** split; candidate pools are drawn from the full corpus (standard
  retrieval setup, documented in the manifest).
- Multi-positive handling: positives are grouped by canonical state hash,
  so a state proved two ways labels both tactics positive.

## Tasks

### T1 PremiseRet (silver) -- state -> mentioned declarations
Mined from tactic text: dotted identifiers inside `[...]` groups
(e.g. `rw [Nat.add_comm]` -> `Nat.add_comm`). Dotted names are overwhelmingly
declaration references; single tokens (`intro`, `h`) are dropped as noise.
**Silver labels**: a mentioned name is relevant-by-use, not verified by Lean.
Query = `state_before`, positives = mined mentions, distractors = mentions
from other steps. Metric: nDCG@10.

### T2 TacticRet -- state -> tactic
Positives = every tactic used at this canonical state in the trace
(multi-positive via state hash). Distractors = tactics from other states.
Metric: MRR@10. (Design's Lean grading 2/1/0 is dropped -- no kernel.)

### T3 TacticInfer -- (before, after) -> tactic
Same as T2 but the query is the transition pair; positives grouped by
(before_hash, after_hash). Fully supported: `state_after` is on all steps.
Metric: MRR@10.

### T4 StateDup -- state -> duplicate states
Positives = other states with the same canonical hash (cap 10 per query).
Distractors = random states. Metric: nDCG@10.

### T5 GoalEquiv -- statement -> equivalent statements
Positives = statements with identical canonical statement hash. Yield is
measured at build time and written to the manifest; if the full trace
yields too few pairs, this task is dropped with a note. Metric: AP.

### T6 Applicable (weak) -- (state, tactic) -> 1/0
Label 1 = the tactic was used at this canonical state in the trace
(true by construction); label 0 = a tactic from another state
(**assumed** negative -- it might coincidentally apply). Metric: AP.

### T7 Invariance -- state triplets
Anchor = state; positive = its canonical renamed variant
(`canonical_form`: hyps -> v0, v1, ... -- semantically identical,
superficially different); negative = another state. Tests whether
embeddings are invariant to hypothesis renaming. Metric: margin accuracy.

### T8 AreaCluster -- statement -> area
Area = top-level directory of `file_path`. Test-split statements with
area labels; the harness clusters embeddings and scores V-measure.

## Outputs

`build_all(records, outdir)` writes `t1.jsonl` ... `t8.jsonl` plus
`manifest.json` (counts, seed, split method, label-source notes).
