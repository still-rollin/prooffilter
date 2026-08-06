# ProofFilter

A hybrid neural-symbolic filtering layer for LLM-driven theorem proving in Lean 4.
ProofFilter sits between a tactic generator and the Lean kernel: a deterministic
symbolic guard rejects malformed tactics in ~0.003 ms, a 2-layer dual-encoder
(~4.5M params) scores the survivors against the proof state in ~4 ms, and a
Confidence-Conditioned Pruning (CCP) policy decides how many candidates reach the kernel.

> **Reproducibility:** every number in the paper is mapped to the script that produces
> it in [REPRODUCIBILITY.md](REPRODUCIBILITY.md). All experiments in `evals/` compute
> their results live; simulation scripts from earlier drafts have been removed.

## Layout

| Path | Contents |
|------|----------|
| `prooffilter/` | Core package: `fast_symbolic_filter.py`, `lightweight_dual_encoder.py`, cross-encoder, mini transformer |
| `evals/` | Real experiments backing the paper (run with `python -m evals.<name>`) |
| `training/` | Dual/cross-encoder training, APRIL hard-negative mining, V5→V9 finetuning |
| `models/` | Trained checkpoints (V5 `massive_neural_filter.pth`, V9 `..._v9_elite.pth`) and vocabs |
| `data/` | Mathlib/miniF2F datasets, GPT-4o audit log |
| `legacy/` | Older prototypes, debug and one-off scripts (unmaintained) |
| `archive/` | Superseded dirs parked for deletion (old src/, checkpoints, duplicate Lean envs, old plots) |
| `paper/` | LaTeX sources and PDFs |
| `plots/` | Figures + `plots/scripts/` generators |
| `docs/` | Reports, including the earlier `HONEST_EVAL_REPORT.md` |
| `logs/` | Training logs (e.g. 303k-pair run in `train.log`) |

## Running the main experiments

```bash
source v2env/bin/activate            # torch, pandas; or pip install -r requirements.txt
export PYTORCH_ENABLE_MPS_FALLBACK=1 # needed on Apple Silicon

python -m evals.eval_fast_symbolic_large    # symbolic guard on 1,008 valid + 1,008 corrupted
python -m evals.exp1_symbolic_only          # symbolic guard on miniF2F states
python -m evals.eval_precise_tau            # dual-encoder τ sweep (τ=0.21…0.25)
python -m evals.latency_benchmark_optimized # symbolic + neural latency
python -m evals.prover_loop_final_audit     # beam-search survival, N=60 (baseline vs greedy vs CCP)
python -m evals.exp3_efficiency_real        # search-volume trim + speedup
python -m evals.exp5_kernel_call_savings    # kernel-call savings breakdown
python -m evals.audit_v9_elite              # V5 vs V9 confidence-gap audit
```

Live GPT-4o + Lean audits (`evals/run_perfect_lean_audit.py` etc.) additionally need
`OPENAI_API_KEY` in the environment and a Lean project with Mathlib on the path
(`lake env lean` must work from the working directory).

## Measured results (2026-08, seeded)

**Kernel-verified** (real `lake env lean` + Mathlib, N=241 miniF2F statements,
W=4 — `evals/kernel_verified_eval.py`): baseline 10.0% → symbolic-only 13.3% →
V5+CCP 13.3% → **V9+CCP 16.2%** solve rate at identical kernel budget (1.62×);
oracle ceiling of the candidate pool is 28.2%, of which V9+CCP recovers 57%
vs 35% for baseline.


Ground-truth path survival on 438 miniF2F theorems with DeepSeek-Prover-V2
proofs as ground truth (D=4, W=4, 1:30 SNR realistic noise, 5 seeds —
`evals/prover_loop_seeded.py`):

| Config (hard noise incl. cross-theorem distractors) | Step-1 recovery | Depth-4 survival |
|--------|----------------:|-----------------:|
| Baseline (first-k) | 13.5 ± 1.7% | 0.1% |
| Symbolic-only | 12.9% | 0.3% |
| Neural greedy V9 (k=1) | 0.0% | 0.0% |
| **ProofFilter V5+CCP** | **56.0 ± 1.0%** | **21.5 ± 0.5%** |
| ProofFilter V9+CCP ⚠️ | 1.8% | 0.2% |

At 1:50 hard noise, V5+CCP sustains **8.5% survival at depth 8** (n=149) where
vanilla collapses by depth 2 (without cross-theorem distractors: 62.3%/30.4%,
18.8% at depth 8). ⚠️ **V9 inversion finding**: the hard-negative
fine-tune overfit to short tactics — on structured proof steps V9 scores
ground truth (0.023) below hallucinations (0.336), while V5 stays healthy
(1.008 vs 0.229). V9 wins only in the short-tactic kernel-verified regime.

Also measured: 74–79% search-volume pruning with a 3.35× effective speedup
(`evals/exp3_efficiency_real.py`, `exp5`); dual-encoder 89.3% recall / 10.8%
hallucination block vs cross-encoder 60.3% / 41.8% at τ=0.21
(`evals/eval_cross_massive_final.py`); filtering latency ~4 ms/candidate.
At 1:50 noise, vanilla search collapses by depth 2 while V9+CCP retains 23.5%
of paths at depth 4, invariant to beam width (`evals/prover_loop_depth_width.py`).
Figures: `plots/*_measured.*`. Full claim-by-claim audit: [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## Requirements

Python 3.10+ (3.11 tested), PyTorch ≥2.1, pandas, numpy; `openai` for the live audits;
Lean 4 + Mathlib for kernel-verified runs. See `requirements.txt`.

## Current status (2026-08-06)

**Done and verified:**
- ✅ Repo cleaned & audited — every reported number traces to a live script; all
  hard-coded/simulated result scripts deleted (in git history only)
- ✅ **Kernel-verified eval, N=241** ([#2](../../issues/2)): 10.0% → 16.2% solve rate
  (1.62×) at equal kernel budget, real `lake env lean`; oracle ceiling 28.2%
- ✅ **Benchmark expanded to N=438** ([#3](../../issues/3)) via DeepSeek-Prover-V2
  released proofs; realistic noise model ([#5](../../issues/5))
- ✅ **V9 inversion finding**: hard-negative fine-tune overfit to short tactics;
  V5 is the structured-proof scorer, V9 short-tactic only
- ✅ Paper (`paper/cicm.tex`) rewritten around measured results; figures regenerated

**In progress:**
- 🔄 Hard-noise survival rerun (cross-theorem proof-step distractors — the control
  test showed V5 partly discriminates "proof-like text" rather than semantics;
  hard-noise numbers will replace the current Table 2 as the honest-hard condition)

**Open roadmap** (GitHub issues):
- [#4](../../issues/4) Statistically powered GPT-4o candidate audit (needs `OPENAI_API_KEY`)
- [#6](../../issues/6) Overleaf: compile rewritten `cicm.tex`, swap in `plots/*_measured.pdf`
- [#7](../../issues/7) Delete `archive/` after paper finalization
- [#8](../../issues/8) Fix symbolic guard length rule (rejects 22% of real structured steps)
- [#9](../../issues/9) Retrain V9 with length-stratified hard negatives (fix the inversion)

Known limitations are listed at the end of [REPRODUCIBILITY.md](REPRODUCIBILITY.md).
