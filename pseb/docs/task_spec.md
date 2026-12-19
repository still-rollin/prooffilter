# PSEB task definitions

All tasks are built by `pseb_tasks.py` from `backend/raw/mathlib_massive_all.json`.
Queries come from the test side of the file-level split (`pseb_splits.file_split`,
seed 0). Retrieval tasks have 99 sampled distractors per query.

| Task | Query → target | Positives | Metric |
|------|----------------|-----------|--------|
| T1 | state → premises | dotted identifiers inside the tactic's `[...]` (`mine_mentions`) | MRR, recall@10 |
| T2 | state → tactic | all tactics used at a state with the same canonical hash | MRR |
| T3 | (state before, state after) → tactic | all tactics used for the same (before, after) pair | MRR |
| T4 | state → duplicate states | states with the same canonical hash (sanity check) | MRR |
| T5 | statement → duplicate statements | statements with the same canonical hash (sanity check) | MRR |
| T6 | (state, 5 tactics) → observed tactic | 1 observed tactic, 4 sampled negatives | accuracy@1 |
| T7 | state → its renamed variant | canonical variant among 9 negatives (up to 5 lexically close) | accuracy@1 |
| T8 | statement → subject area | second component of `file_path` | accuracy (`pseb_t8_baseline.py`) |

T6 negatives are sampled from other states and may occasionally be valid.
T1 labels are mined from tactic text, not from elaboration; see Sec. V-B of
the paper for their precision and recall against LeanDojo annotations.
