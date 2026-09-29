# ProofFilter

A neural-symbolic selection layer for LLM-driven theorem proving in Lean 4.
ProofFilter sits between a tactic generator and the Lean kernel: a
deterministic symbolic guard rejects malformed tactics in ~0.02 ms, a
2-layer cross-encoder (~6.9M params) scores the survivors against the
proof state in ~4.5 ms, and Confidence-Conditioned Pruning (CCP) decides
how many candidates reach the kernel.

Paper: [`paper/main_6page.tex`](paper/main_6page.tex) /
[`paper/main_6page.pdf`](paper/main_6page.pdf) (LLNCS). Headline result: a
replay audit against DeepSeek-Prover-V2's released proofs on miniF2F,
every selection verified through the real kernel, raises solve rate from
12.7% to 71.8% (5.7×, 91% of the 79.0% oracle ceiling) at identical kernel
budget. A stage ablation decomposes this: the neural scorer is the quality
engine, the symbolic guard trades ~16pp of solve rate for a 6.4× speedup,
and CCP is a measured no-op under the paper's beam cap.

> **Reproducibility:** every claim in the paper maps to a runnable script
> in [REPRODUCIBILITY.md](REPRODUCIBILITY.md) and the paper's own
> Appendix A. This repo has been pruned to keep only what backs a paper
> claim or is a direct dependency of something that does — no simulated
> results, no dead experiment branches.

## Layout

| Path | Contents |
|------|----------|
| `prooffilter/` | Core package: `fast_symbolic_filter.py` (guard), `lightweight_dual_encoder.py` (scorer), `lightweight_cross_encoder.py` (4-layer comparison variant), `device.py` |
| `evals/` | Experiments backing the paper (`python -m evals.<name>`) |
| `training/` | Hard-negative mining and fine-tuning for the V9 scorer lineage (v3→v4→v5) |
| `models/` | Checkpoints: V5 base (`massive_neural_filter.pth`), V9 lineage (`_v9_elite`, `_v9_v2`, `_v9_v3`, `_v9_v4`, `_v9_v5`), the 4-layer comparison model (`cross_encoder_massive_65k.pth`), and `universal_vocab.json` |
| `data/` | The two datasets code actually loads: miniF2F statements CSV and DeepSeek-Prover-V2's released proofs |
| `datasets/` | Hard-negative training triplets (APRIL, DeepSeek v3/v4, family v5) |
| `backend/raw/mathlib_massive_all.json` | The 303,227-pair Mathlib training source |
| `paper/` | LaTeX source, bib, figures, and the compiled PDF |
| `logs/` | Resumable kernel-verification caches and result JSON/logs backing every table |
| `envs/algebra_subset/` | The Lean 4 + Mathlib project `lake env lean` runs against |

## Running the main experiments

```bash
source v2env/bin/activate            # torch, pandas; or pip install -r requirements.txt
export PYTORCH_ENABLE_MPS_FALLBACK=1 # needed on Apple Silicon

# Symbolic guard: 91.5% valid recall, 74.6% corrupted rejection
python -m evals.eval_fast_symbolic_large

# Replay audit (Table 1 / Fig. 1): the headline 12.7% -> 71.8% result
python -m evals.deepseek_replay_audit

# Stage ablation (Fig. 2): decomposes the pipeline into guard/scorer/CCP
python -m evals.ablate_replay_selection

# Tactic-identity bias probe backing the Limitations section
python -m evals.diagnose_tactic_bias

# Kernel-verified selection, N=241, 5 seeds (Table 2)
python -m evals.kernel_verified_eval_multiseed

# Path survival under adversarial noise, N=438, 5 seeds (Table 3)
python -m evals.prover_loop_seeded
python -m evals.eval_v9_v3_survival

# Cost (Sec. 3.4): per-candidate latency, pruning, kernel-call savings
python -m evals.measure_kernel_latency
python -m evals.measure_selection_cost

# Lexical-prior gameability probe (Limitations)
python -m evals.ablate_lexical_prior
```

Kernel-verified runs need a working Lean 4 + Mathlib install
(`lake env lean` must succeed from `envs/algebra_subset/`).
`evals/live_generator_audit.py` additionally needs `OPENAI_API_KEY` and is
the one experiment in the paper's roadmap (closing the loop with a live
generator) rather than already run.

## Requirements

Python 3.10+ (3.11 tested), PyTorch ≥2.1, pandas, numpy; Lean 4 + Mathlib
for kernel-verified runs. See `requirements.txt`.

Full claim-by-claim audit: [REPRODUCIBILITY.md](REPRODUCIBILITY.md).
