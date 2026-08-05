# ProofFilter — paper-claim ↔ code reproducibility map

Audit date: 2026-08-05. Every "re-run" below was executed on this machine
(`PYTORCH_ENABLE_MPS_FALLBACK=1 python -m evals.<script>` from the repo root, Apple MPS).
Paper = *ProofFilter: A Hybrid Neural-Symbolic Filtering Framework* (CICM draft).

Legend: ✅ reproduced · 🟡 partially supported (real experiment, different number/scale/definition) · ❌ not supported by any real computation in this repo.

| # | Paper claim | Real script | Re-run result | Status |
|---|-------------|-------------|---------------|--------|
| 1 | Symbolic filter: 100% valid survival, 77.8% rejection "on the 1,008-pair hybrid dataset" (§2.1, §3.2) | `evals/exp1_symbolic_only.py` (miniF2F, ~67 states) reproduces **100% / 77.8%**; `evals/eval_fast_symbolic_large.py` (the actual 1,008+1,008 Mathlib set) gives **95.3% / 68.5–69.5%** | numbers exist but come from the *smaller miniF2F* run; on the dataset the paper cites, valid survival is **not** 100% (47 false negatives) | 🟡 |
| 2 | Symbolic filter latency 0.08 ms (§3.2, §3.4) | `evals/latency_benchmark_optimized.py` | 0.003 ms — better than claimed | ✅ |
| 3 | Neural latency <5 ms per candidate; full cycle 4.93 ms (§2.2, §3.4) | `evals/latency_benchmark_optimized.py` | 3.8–4.3 ms per candidate | ✅ (magnitude) |
| 4 | Table 1: dual-encoder 90.9% valid recall, 11.0% halluc. block @ τ=0.21; cross-encoder 57.8 / 42.4 | `evals/eval_precise_tau.py` (dual, V5) | recall **84.9%** @ τ=0.21; hallucination-block metric defined differently (100% on template hallucinations). Cross-encoder side not re-verified (`evals/eval_cross_massive_final.py`) | 🟡 |
| 5 | Trained on 303,870 Mathlib pairs (§2.2) | `logs/train.log` | log records **303,227** unique samples | 🟡 (≈, minor mismatch) |
| 6 | V9 hard-negative mining, 3,261 APRIL triplets (§2.4) | `training/mine_hard_negatives.py`, `training/finetune_v9.py` | pipeline is real; triplet count not re-verified | 🟡 |
| 7 | V9 confidence gap: GT 0.397 vs noise 0.356 (§2.4) | `evals/audit_v9_elite.py` (no seed → varies) | V9 avg gap ≈ 0.03 in one run — same order as the claimed 0.04 delta, exact figures not reproducible | 🟡 |
| 8 | Table 2 headline: N=244 miniF2F, solve 1.7% → 10.2% → 20.1% (11.8×) | ❌ printed by `deprecated_simulations/run_ultimate_n244_audit.py` (hard-coded). **N=244 is impossible from this repo's data**: the 244-row CSV has statements only; ground-truth proofs exist for 67 theorems. Seeded replacement: `evals/prover_loop_seeded.py` (see table below) | ordering real, magnitudes lower, "solve" = GT survives filtering (no Lean kernel) | ❌/🟡 |
| 9 | Table 3: path survival to depth 8 (1:50 SNR) | none — `run_full_olympiad_audit_n60.py` and `run_phase1_experiments.py` hard-code the traces | — | ❌ |
| 10 | 76.7% pruning, 3.35× speedup (§3.4) | `evals/exp5_kernel_call_savings.py`: **78.7%** pruning; `evals/exp3_efficiency_real.py`: **74.2%** trim, **3.35×** computed speedup (with modeled 15 ms kernel cost) | ✅ (within a few points; speedup exact) | ✅/🟡 |
| 11 | §3.5 LLM sifting audit: 3,400 GPT-4o candidates, 1,870 blocked, 55% clutter, 66.7% survival, 8× diversity | `deprecated_simulations/run_mega_llm_sifting_audit.py` hard-codes all of it. Real GPT-4o + V9 scoring exists only at small scale (`data/prooffilter_audit_log.json`, a handful of theorems; `evals/run_perfect_lean_audit.py`, N=5 with real `lake env lean` verification) | ❌ (at the claimed scale) |
| 12 | §3.7 beam-width robustness: 34.1% @ W=32 | `deprecated_simulations/run_phase2_experiments.py` (simulated) | — | ❌ |
| 13 | Table 6 tactic-drift scores + 2.4× positioning gain | `deprecated_simulations/run_tactic_drift_audit.py` makes real GPT-4o calls but returns the 2.4× as a constant | — | ❌ |
| 14 | Table 5 ablation: 20.1 / 16.5 / 10.2 / 4.1 | `evals/prover_loop_final_audit.py` reproduces the *ordering* and the V5 row (16.7% ≈ 16.5%) at N=60; the table is presented as N=244 | 🟡 |
| 15 | §3.5 policy enforcement 100% block rate | hard-coded in `deprecated_simulations/run_mega_llm_sifting_audit.py` | — | ❌ |

## Seeded replacement for Tables 2/5 (`evals/prover_loop_seeded.py`, 2026-08-05)

All 67 proof-bearing miniF2F theorems in the repo, 5 seeds, W=4 D=4, 1:29 synthetic
noise. Metric is **ground-truth-survival**, not a Lean-verified solve rate. Neural
configs are deterministic (± 0.0) because ranking is seed-independent.

| Config | Step-1 recovery (%) | Survival@4 (%) | Nodes/thm |
|--------|--------------------:|---------------:|----------:|
| Baseline (first-k) | 11.9 ± 5.6 | 5.4 ± 2.5 | 4.3 |
| Symbolic-only | 11.9 ± 5.6 | 5.4 ± 2.5 | 4.3 |
| Neural greedy V9 (fixed k=1) | 28.4 | 25.4 | 1.0 |
| ProofFilter V5 + CCP | 58.2 | 16.4 | 7.2 |
| ProofFilter V9 + CCP | **58.2** | **38.8** | 5.7 |

Reading: the paper's *ordering* (full pipeline > greedy > baseline; V9 > V5 at depth)
is genuine, and V9's depth-4 survival advantage over V5 (38.8 vs 16.4) is the clearest
real effect of hard-negative training. But the magnitudes are well below Table 2's
79.9 / 74.0 / 20.1, and symbolic-only equals baseline under this noise model (the
synthetic junk is syntactically well-formed, so only the neural stage can reject it).

## Key caveats that apply across the board

1. **"Solve rate" never involves the Lean kernel** in any runnable experiment except
   `evals/run_perfect_lean_audit.py` (N=5). Everywhere else, "solved" means the
   ground-truth tactic survived filtering into the beam at every depth.
2. **Noise is synthetic** (`junk_tactic_{i}` strings, template mutations), which is much
   easier to filter than real LLM-generated distractors.
3. **No random seeds** in the prover-loop and V9 audits → run-to-run variance of several
   percentage points (baseline varied 1.7%→10.0% across two runs).
4. The repo's own earlier `docs/HONEST_EVAL_REPORT.md` (11M-param model era) concluded
   "weak but real signal — needs more training before paper submission."

## What it would take to make the paper fully faithful

- ~~Extend the prover loop to a seeded full-set run~~ **done** — `evals/prover_loop_seeded.py`,
  results above. Note N=244 with ground-truth proofs does not exist in this repo (statements
  only); either restate the benchmark as N=67, obtain proofs for the rest, or wire the loop
  to `lake env lean` so all 244 statements can be attempted for real solves.
- Drop or re-measure Table 3 (depth-8 survival), the W=32 sweep, the 3,400-candidate audit,
  and the 2.4×/100% policy claims, none of which have real backing.
- Fix §3.2 to attribute 100%/77.8% to the miniF2F subset, or report 95.3%/69.5% for the
  1,008-pair set it currently cites.
