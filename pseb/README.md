# PSEB: Proof-State Embedding Benchmark for Lean 4

Code, results and task specifications for Study II of the paper (see `../paper/main.tex`, Sec. 5). PSEB defines eight kernel-free retrieval tasks over normalised Lean 4 proof states, built from the 303,870 proof steps in `../backend/raw/mathlib_massive_all.json` (64,031 theorems).

## Layout

| Path | Purpose |
|------|---------|
| `pseb_normalize.py` | proof-state normalisation: unicode and ASCII views, hypothesis renaming by first appearance, SHA-1 state hash |
| `pseb_splits.py` | random and file-level train/dev/test splits |
| `pseb_tasks.py` | builders for tasks T1-T8 (JSONL plus manifest) |
| `pseb_baselines.py` | random, BM25 and MiniLM baselines |
| `pseb_reprover_baseline.py` | ReProver retriever baseline on T1 |
| `pseb_t7_suite.py`, `pseb_t8_baseline.py` | renaming-sensitivity probe and subject-area baseline |
| `pseb_leakage.py`, `pseb_coverage_split.py` | train/test leakage and statement-coverage analyses |
| `pseb_audit_trace.py`, `pseb_scan_symbols.py`, `pseb_tactic_freq.py`, `pseb_spotcheck.py`, `pseb_probe_pilot.py` | trace audit, non-ASCII inventory, tactic frequencies, label spot-checks, Lean probe of T1 mentions |
| `test_*.py` | self-tests for normalisation, splits and task builders |
| `docs/task_spec.md` | definition of each task and the source of its labels |
| `results/` | saved outputs behind the numbers in the paper |

## Running

Python 3.10+. The tests and task builders use the standard library only; the baselines need `rank_bm25` and `sentence-transformers`, and the ReProver baseline needs `torch` and `transformers`.

```bash
cd pseb
python test_normalize.py && python test_splits.py && python test_tasks.py

python pseb_audit_trace.py     # schema audit, writes a 200-theorem sample
python pseb_tasks.py           # build T1-T8 (see the script for full-corpus options)
python pseb_baselines.py --tasks-dir tasks_full --out baseline_results.json
```

The full task files (`tasks_full/`, about 1 GB) are not committed; they are rebuilt deterministically by `pseb_tasks.py`.

## Labels

T1 premise labels are silver: dotted identifiers mined from tactic text. Against 255,320 LeanDojo-annotated steps they reach precision 0.954 and recall 0.404. See `docs/task_spec.md` and Sec. 5.2 of the paper for details and limits.
