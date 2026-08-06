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
| 4 | Table 1: dual-encoder 90.9% valid recall, 11.0% halluc. block @ τ=0.21; cross-encoder 57.8 / 42.4 | `evals/eval_cross_massive_final.py` (head-to-head, N=1000, τ=0.21) | dual **89.3 / 10.8**, cross **60.3 / 41.8** — within ~1.5–2.5 points of the paper across all four cells | ✅ (≈, tex updated to re-measured values) |
| 5 | Trained on 303,870 Mathlib pairs (§2.2) | `logs/train.log` | log records **303,227** unique samples | 🟡 (≈, minor mismatch) |
| 6 | V9 hard-negative mining, 3,261 APRIL triplets (§2.4) | `training/mine_hard_negatives.py`, `training/finetune_v9.py` | pipeline is real; triplet count not re-verified | 🟡 |
| 7 | V9 confidence gap: GT 0.397 vs noise 0.356 (§2.4) | `evals/audit_v9_elite.py` (no seed → varies) | V9 avg gap ≈ 0.03 in one run — same order as the claimed 0.04 delta, exact figures not reproducible | 🟡 |
| 8 | Table 2 headline: N=244 miniF2F, solve 1.7% → 10.2% → 20.1% (11.8×) | ❌ printed by `run_ultimate_n244_audit.py` (simulation script, removed — in git history) (hard-coded). **N=244 is impossible from this repo's data**: the 244-row CSV has statements only; ground-truth proofs exist for 67 theorems. Seeded replacement: `evals/prover_loop_seeded.py` (see table below) | ordering real, magnitudes lower, "solve" = GT survives filtering (no Lean kernel) | ❌/🟡 |
| 9 | Table 3: path survival to depth 8 (1:50 SNR) | fabricated as printed; real replacement measured by `evals/prover_loop_depth_width.py`: baseline 5.7/0.0/0.0% and V9+CCP 58.2/18.9/23.5% at depths 1/2/4 (n=67/37/17); both collapse to 0% at depths 6/8 (n=6/4) — the claimed 14%/4% tail does not occur | tex Table 3 rewritten to the measured depths 1–4 | ❌→✅ (replaced) |
| 10 | 76.7% pruning, 3.35× speedup (§3.4) | `evals/exp5_kernel_call_savings.py`: **78.7%** pruning; `evals/exp3_efficiency_real.py`: **74.2%** trim, **3.35×** computed speedup (with modeled 15 ms kernel cost) | ✅ (within a few points; speedup exact) | ✅/🟡 |
| 11 | §3.5 LLM sifting audit: 3,400 GPT-4o candidates, 1,870 blocked, 55% clutter, 66.7% survival, 8× diversity | `run_mega_llm_sifting_audit.py` (simulation script, removed — in git history) hard-codes all of it. Real GPT-4o + V9 scoring exists only at small scale (`data/prooffilter_audit_log.json`, a handful of theorems; `evals/run_perfect_lean_audit.py`, N=5 with real `lake env lean` verification) | ❌ (at the claimed scale) |
| 12 | §3.7 beam-width robustness: 34.1% @ W=32 | fabricated as printed; real sweep (`evals/prover_loop_depth_width.py`, 1:50 SNR) shows the *opposite shape*: ProofFilter is width-invariant (23.5% at all W — CCP keeps the same set), baseline *improves* with width (16.5% ± 10.5 @ W=32) at ~8× kernel cost | tex rewritten to the measured result (width-invariance at fractional cost) | ❌→✅ (replaced) |
| 13 | Table 6 tactic-drift scores + 2.4× positioning gain | `run_tactic_drift_audit.py` (simulation script, removed — in git history) makes real GPT-4o calls but returns the 2.4× as a constant | — | ❌ |
| 14 | Table 5 ablation: 20.1 / 16.5 / 10.2 / 4.1 | `evals/prover_loop_final_audit.py` reproduces the *ordering* and the V5 row (16.7% ≈ 16.5%) at N=60; the table is presented as N=244 | 🟡 |
| 15 | §3.5 policy enforcement 100% block rate | hard-coded in `run_mega_llm_sifting_audit.py` (simulation script, removed — in git history) | — | ❌ |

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

## Kernel-verified evaluation (`evals/kernel_verified_eval.py`, 2026-08-05)

The proxy-metric gap is now closed: this experiment submits every selected candidate
to the **real Lean 4 kernel** (`lake env lean`, Mathlib pinned, envs/algebra_subset).
N=241 of the 244 miniF2F statements (3 fail to compile), W=4, seed 42, 30 candidates
per theorem (8 plausible closers + 22 noise: hallucinated lemmas, malformed syntax,
markdown fences). 2,294 unique attempts verified in 39 batches; verdicts cached in
`logs/kernel_eval_state.json` (fully resumable/deterministic).

| Config | Kernel-verified solve rate | Kernel calls/thm | Solves per 100 calls |
|--------|---------------------------:|-----------------:|---------------------:|
| Baseline (first-4) | 10.0% | 4.0 | 2.5 |
| Symbolic-only | 13.3% | 4.0 | 3.3 |
| V5 + CCP | 13.3% | 4.0 | 3.3 |
| **V9 + CCP** | **16.2%** | 4.0 | **4.0** |

Oracle ceiling: verifying all 8 plausible closers on every statement shows **28.2%**
(68/241) of theorems are solvable from this candidate pool at all (top tactics:
aesop 32, omega 30, nlinarith 27, ring_nf 27). V9+CCP thus recovers **57% of the
achievable ceiling** within a 4-call budget vs 35% for the baseline.

Reading: at an identical kernel budget, the full pipeline solves **1.62×** more
theorems than vanilla selection, and the ordering (V9 > V5 = symbolic > baseline)
matches the survival experiments. Note the honest contrast with the former fabricated
Table 2 (1.7% → 20.1%, 11.8×): the real baseline is stronger than the fabricated one,
and the real improvement is 1.62×, not 11.8×. With malformed candidates now present
in the noise pool, the symbolic filter's contribution is visible (+3.3 pts over
baseline), addressing the ablation concern from the survival protocol.

## N=438 expansion and the V9 inversion finding (2026-08-06)

`data/minif2f_deepseek_proofs.json` expands the proof-annotated benchmark from 67 to
**438 miniF2F theorems** using complete Lean 4 proofs released by DeepSeek-Prover-V2
(216 overlap our 244-statement set; steps are structured, median 126 chars). The
survival harnesses now also use a realistic noise mix (malformed + hallucinated +
junk). Two major findings from the N=438 seeded run (1:30 SNR, W=4, 5 seeds):

| Config | Step-1 recovery | Survival@4 |
|--------|----------------:|-----------:|
| Baseline | 13.0 ± 1.2% | 0.3% |
| Symbolic-only | 11.4 ± 1.1% | 0.3% |
| Greedy V9 (k=1) | 0.1% | 0.0% |
| **V5 + CCP** | **62.3%** | **30.4%** |
| V9 + CCP | 1.8% | 0.2% |

1. **V9 inverts on realistic structured proofs.** Diagnostic (40-theorem sample):
   V9 scores ground-truth DeepSeek steps at **0.023** — *below* junk (0.231) and
   *below hallucinations (0.336)* — while V5 scores GT at 1.008 vs junk 0.229.
   The APRIL hard-negative fine-tune overfit V9 to short single-line Mathlib-style
   tactics; on long structured `have`-block steps it actively prefers hallucinations.
   (Consistent with the kernel-verified eval, where candidates are short single
   tactics and V9 > V5.) The paper's V9 narrative must be scoped accordingly.
2. **The symbolic spam-guard rejects 22% of real structured steps** (749/807 of its
   rejects are the 300-char/50-token length rule) — the "never blocks a valid
   tactic" claim fails on realistic proofs and the guard needs a length-rule fix.

**Hard-noise control (2026-08-06).** A control test showed V5 scores wrong-theorem
proof steps nearly as high as right-theorem ones (0.942 vs 1.024, 77% pairwise) —
i.e., part of its signal is "proof-like text", not semantics. The harness therefore
gained a hard-noise mode: 4 real proof steps from *other* theorems per round (the
distractor class real LLM generators actually emit). Result — the V5 pipeline
largely survives the harder test:

| Config (hard noise) | Step-1 recovery | Survival@4 |
|--------|----------------:|-----------:|
| Baseline | 13.5 ± 1.7% | 0.1% |
| **V5 + CCP** | **56.0 ± 1.0%** | **21.5 ± 0.5%** |
| V9 + CCP | 1.8% | 0.2% |

Degradation vs standard noise is modest (62.3→56.0 step-1, 30.4→21.5 survival@4):
the lexical-grounding prior plus the model's semantic edge keeps the ground truth
in the beam even against plausible well-formed distractors. Hard-noise numbers are
the paper's headline condition.

Depth and width at N=438, **hard noise** (1:50 SNR + cross-theorem distractors,
5 seeds): V5+CCP survives **55.9 / 38.9 / 25.5 / 15.0 / 8.5%** at depths 1/2/4/6/8
(baseline: 7.0 / 0.5 / 0 / 0 / 0). Width: V5+CCP 26.0% @ W=4 → 32.7% @ W≥8
(near-invariant); baseline 15.8% only at W=32. Standard-noise numbers below for
comparison (`evals/prover_loop_depth_width.py`, `HARD_NOISE=0`):

| Config | d=1 (n=438) | d=2 (437) | d=4 (355) | d=6 (240) | d=8 (149) |
|--------|------------:|----------:|----------:|----------:|----------:|
| Baseline | 6.9% | 0.8% | 0.1% | 0.0% | 0.0% |
| **V5 + CCP** | **62.3%** | **46.5%** | **36.3%** | **26.2%** | **18.8%** |
| V9 + CCP | 1.8% | 0.2% | 0.0% | 0.0% | 0.0% |

Width sweep (survival@4): V5+CCP is width-invariant at 36.3% for W=4..32; baseline
reaches 14.8% only at W=32 (~8× kernel cost). The deep-search story the paper
originally claimed (survival to depth 8) is now real — with V5, not V9.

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

## Paper rewrite (2026-08-05)

`paper/cicm.tex` has been rewritten against the verified numbers: abstract/intro headline
is now 7.2× depth-4 GT-survival on N=67 (with the metric defined explicitly as a proxy);
Tables 2, 3, and 5 carry the seeded measurements; Table 1 carries the re-measured
head-to-head; the 3,400-candidate audit, 34.1% width claim, 2.4× drift factor, 100%
policy-block, and depth-6/8 tail were removed or replaced with measured results; a
Limitations section now states the proxy-metric, N=67, and synthetic-noise caveats.
The tex compiles on Overleaf-style setups only (llncs.cls and the .bib are not in-repo).

## What it would take to make the paper fully faithful

- ~~Extend the prover loop to a seeded full-set run~~ **done** — `evals/prover_loop_seeded.py`,
  results above. Note N=244 with ground-truth proofs does not exist in this repo (statements
  only); either restate the benchmark as N=67, obtain proofs for the rest, or wire the loop
  to `lake env lean` so all 244 statements can be attempted for real solves.
- Drop or re-measure Table 3 (depth-8 survival), the W=32 sweep, the 3,400-candidate audit,
  and the 2.4×/100% policy claims, none of which have real backing.
- Fix §3.2 to attribute 100%/77.8% to the miniF2F subset, or report 95.3%/69.5% for the
  1,008-pair set it currently cites.
