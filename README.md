# ProofFilter

Selection layer between a Lean 4 tactic generator and the Lean kernel, plus
PSEB, a kernel-free benchmark for Lean proof-state retrieval.
Paper: [`paper/main.pdf`](paper/main.pdf).

## ProofFilter

Ranks candidate tactics so that the best few reach the kernel first. It has
three stages:

1. **Rule-based guard** (optional): 19 deterministic rules, ~0.02 ms per tactic.
2. **Neural scorer**: 2-layer cross-encoder, 6.9M parameters.
3. **Adaptive cutoff**: widens the selection when the scorer is unsure.

**Result.** On a replay audit of DeepSeek-Prover-V2's miniF2F proofs (438
theorems, 30 candidates each, every selection checked by Lean), solve rate rises
from 12.1% to 71.8% at the same kernel budget (3-seed mean; oracle ceiling 79.0%).
The guard lowers solve rate to 55.8% but gives a 6.3x speedup, so it is off by
default. The cutoff selects the same candidates as plain top-4 under this budget.

## PSEB

Eight deterministic retrieval tasks over 303,870 Mathlib proof steps, with no
kernel in the loop, plus a validation of its premise labels against gold
annotations. See [`pseb/README.md`](pseb/README.md).

## Layout

| Path | Contents |
|------|----------|
| `prooffilter/` | Guard, scorer |
| `evals/` | Every experiment in the paper (`python -m evals.<name>`) |
| `training/` | Scorer fine-tuning scripts |
| `models/` | Checkpoints and vocabulary |
| `data/`, `datasets/`, `backend/raw/` | Inputs and training data |
| `pseb/` | PSEB builders, tests, baselines |
| `logs/` | Cached results and Lean verdicts |
| `envs/algebra_subset/` | Lean + Mathlib environment |
| `paper/` | Paper source and PDF |

## Reproducing

```bash
source v2env/bin/activate            # or: pip install -r requirements.txt
export PYTORCH_ENABLE_MPS_FALLBACK=1 # Apple Silicon

python -m evals.deepseek_replay_audit       # headline replay audit
python -m evals.ablate_replay_selection     # per-stage ablation
python -m evals.kernel_verified_eval_multiseed
python -m evals.measure_selection_cost
```

Kernel-verified experiments need Lean 4 and Mathlib (`lake env lean` must work
in `envs/algebra_subset/`). Python 3.10+, PyTorch 2.1+. Every reported number is
mapped to its script in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).
