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
| `datasets/` | APRIL and DeepSeek cross-theorem hard-negative training triplets |
| `paper/` | LaTeX sources for the finalized papers |
| `plots/` | Figures + `plots/scripts/` generators |
| `docs/` | `HONEST_EVAL_REPORT.md`, an early honest self-assessment kept for context |
| `logs/` | Training logs (e.g. 303k-pair run in `train.log`), `kernel_eval_state.json` |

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

## Measured results (2026-09, seeded)

**Kernel-verified** (real `lake env lean` + Mathlib, N=241 miniF2F statements,
W=4, 5 seeds — `evals/kernel_verified_eval_multiseed.py`): baseline
10.0±1.0% → symbolic-only 13.9±0.9% → V5+CCP 13.6±0.3% → V9\_orig+CCP
16.3±0.2% → **V9-v4+CCP 16.8±0.5%** solve rate at identical kernel budget
(1.68×); oracle ceiling of the candidate pool is 28.2%, of which V9-v4+CCP
recovers 60% vs 35% for baseline.

Ground-truth path survival on 438 miniF2F theorems with DeepSeek-Prover-V2
proofs as ground truth (D=4, W=4, 1:30 SNR realistic noise, 5 seeds —
`evals/prover_loop_seeded.py`, `evals/eval_v9_v3_survival.py`):

| Config (hard noise incl. cross-theorem distractors) | Step-1 recovery | Depth-4 survival |
|--------|----------------:|-----------------:|
| Baseline (first-k) | 13.5 ± 1.7% | 0.1% |
| Symbolic-only | 19.1 ± 2.7% | 0.7% |
| Neural greedy V9\_orig (k=1) | 0.4% | 0.0% |
| ProofFilter V9\_orig+CCP | 2.3% | 0.2% |
| ProofFilter V5+CCP | 83.9 ± 0.6% | 39.5 ± 1.1% |
| **ProofFilter V9-v4+CCP** | **88.3 ± 0.6%** | **57.5 ± 0.8%** |

At 1:50 hard noise, V5+CCP sustains **22.1% survival at depth 8** (n=149)
where vanilla collapses by depth 4. **V9 inversion, diagnosed and fixed**:
the original hard-negative fine-tune (V9\_orig) overfit to short tactics —
on structured proof steps it scores ground truth (0.023) below
hallucinations (0.336), while V5 stays healthy (1.008 vs 0.229). We traced
this to a length confound in the mining data (fixed in V9-v2, `training/
mine_hard_negatives_v2.py`) compounded by a domain shift (APRIL's negatives
are Mathlib-native, never exposing V9 to DeepSeek-style long steps). Mining
hard negatives directly from the target distribution instead — real
proof steps borrowed cross-theorem, scored against the model being refined
(`training/mine_hard_negatives_v3.py`, `_v4.py`) — produces **V9-v4**, which
beats V5 in *both* regimes (88.3%/57.5% vs 83.9%/39.5% long-structured,
16.8% vs 13.6% short-tactic) and is now the default scorer.

Also measured: 74–79% search-volume pruning with a 3.35× effective speedup
(`evals/exp3_efficiency_real.py`, `exp5`); dual-encoder 89.3% recall / 10.8%
hallucination block vs cross-encoder 60.3% / 41.8% at τ=0.21
(`evals/eval_cross_massive_final.py`); filtering latency ~4 ms/candidate.
At 1:50 noise with the gap-conditioned CCP threshold, V5+CCP gains sharply
from one beam-width widening step (47.4%→76.6%, W=4→W=8) and is invariant
beyond that (`evals/prover_loop_depth_width.py`).
Figures: `plots/*_measured.*`. Full claim-by-claim audit: [REPRODUCIBILITY.md](REPRODUCIBILITY.md).
Papers: [`paper/short_paper.tex`](paper/short_paper.tex) (finalized, 5-page) and
[`paper/cicm_6page.tex`](paper/cicm_6page.tex) (fuller 6-7 page draft), both
compiled against these numbers.

## Requirements

Python 3.10+ (3.11 tested), PyTorch ≥2.1, pandas, numpy; `openai` for the live audits;
Lean 4 + Mathlib for kernel-verified runs. See `requirements.txt`.

## Current status (2026-09-11)

**Done and verified:**
- ✅ Repo cleaned & audited — every reported number traces to a live script; all
  hard-coded/simulated result scripts deleted (in git history only); superseded
  paper drafts, a bib file with fabricated placeholder citations, and the 174MB
  `archive/` directory of parked-for-deletion old code all removed ([#7](../../issues/7))
- ✅ **Kernel-verified eval, N=241, 5 seeds** ([#2](../../issues/2)): 10.0%→16.8%
  solve rate (1.68×) at equal kernel budget, real `lake env lean`; oracle
  ceiling 28.2%; `logs/kernel_eval_state.json` (the resumable verification
  cache) is tracked so this is checkable without re-running every kernel call
- ✅ **Benchmark expanded to N=438** ([#3](../../issues/3)) via DeepSeek-Prover-V2
  released proofs; realistic noise model ([#5](../../issues/5))
- ✅ **Symbolic filter hardened** against real LLM output patterns (markdown
  fences, Lean 3 syntax leakage, degenerate repetition) — false-positive rate
  on real valid tactics 9.2%→3.5%, no regression on any existing benchmark
- ✅ **Kernel-verification harness bugs fixed**: a multi-line-candidate
  line-shift bug and a `sorry`-as-warning-not-error blind spot, both of which
  silently corrupted verdicts for any real (non-hand-crafted) candidate
- ✅ **CCP redesigned**: the static `S_max>0.6` cutoff replaced with a
  gap-conditioned threshold between the top two candidates' scores
- ✅ **V9 inversion, diagnosed and fixed** ([#9](../../issues/9), now closed): traced
  to a length confound (fixed in V9-v2) compounded by a domain shift; V9-v4,
  fine-tuned on hard negatives mined directly from the DeepSeek target
  distribution, beats V5 in both the short-tactic and long-structured-proof
  regimes and is now the default scorer
- ✅ Papers (`paper/short_paper.tex`, `paper/cicm_6page.tex`) rewritten around
  current measured results, including three reviewer-style critiques from an
  internal review pass (Table 2 confidence interval, selection-accuracy
  framing for the kernel-verified claim, and the V5-vs-V9 resolution above)

**Open roadmap** (GitHub issues):
- [#4](../../issues/4) Statistically powered live-generator candidate audit (Ollama
  pilot and GPT-4o/Gemini spot-checks done at small scale; not yet scaled)
- [#8](../../issues/8) Fix symbolic guard length rule (rejects 22% of real structured steps)

Known limitations are listed at the end of [REPRODUCIBILITY.md](REPRODUCIBILITY.md).
