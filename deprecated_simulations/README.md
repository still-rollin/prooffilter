# ⚠️ Deprecated simulation scripts — DO NOT CITE

Every script in this directory prints **hard-coded or simulated numbers**. None of them
perform the measurement their output claims. They are kept only for provenance
(several numbers in early drafts of the ProofFilter paper trace back to these files),
so that it is always possible to tell which reported figures were real and which were not.

Examples of what "simulated" means here:

- `run_ultimate_n244_audit.py` — prints `Solve Rate: 20.1%` from the literal constant
  `final_sr = 20.1`; the loop only calls `time.sleep()`.
- `run_full_olympiad_audit_n60.py` — the depth-survival "trace" is a hand-written list.
- `run_real_csv_n244_audit.py` — loads the real model but computes "solved" as `i % 5 != 0`.
- `benchmark_prover_real.py` — survival arrays are literals; no model is ever invoked.
- `run_mega_llm_sifting_audit.py` — the 3,400 / 1,870 / 55% figures are constants.

Real, runnable versions of these experiments live in `evals/`.
See `REPRODUCIBILITY.md` at the repo root for the claim-by-claim mapping.
