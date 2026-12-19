# PSEB

Kernel-free retrieval tasks over Lean 4 proof states, built from
`../backend/raw/mathlib_massive_all.json`. Task definitions:
[`docs/task_spec.md`](docs/task_spec.md). Saved outputs: `results/`.

## Running

```bash
cd pseb
python pseb_audit_trace.py      # writes pseb_sample_200.json, used by the tests
python test_normalize.py && python test_splits.py && python test_tasks.py && python test_baselines.py
python pseb_tasks.py ../backend/raw/mathlib_massive_all.json tasks_full   # not committed
python pseb_baselines.py --tasks-dir tasks_full --out baseline_results.json
```

Tests, task builders and the BM25 baseline use the standard library only.
The MiniLM baseline needs `sentence-transformers`; the ReProver baseline needs
`torch` and `transformers`.
