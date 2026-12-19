# ProofFilter

Code and data for the paper *Which Tactics/Candidates Deserve a Kernel Call?
Selection and Retrieval Benchmarking for Lean 4 Neural Theorem Proving*
(under review).

- **ProofFilter** ranks candidate tactics before they are sent to the Lean
  kernel: an optional rule-based guard (`prooffilter/fast_symbolic_filter.py`),
  a 2-layer transformer scorer (`prooffilter/lightweight_dual_encoder.py`) and
  an adaptive cutoff (`evals/kernel_verified_eval.py`).
- **PSEB** is a set of kernel-free retrieval tasks over Mathlib proof states
  (`pseb/`).

## Layout

| Path | Contents |
|------|----------|
| `prooffilter/` | Guard and scorer |
| `evals/` | Experiments |
| `training/` | Training and fine-tuning scripts |
| `models/` | Checkpoints and vocabulary (Git LFS) |
| `data/`, `datasets/`, `backend/raw/` | Inputs and training data (`backend/raw/` in Git LFS) |
| `logs/` | Saved outputs and cached kernel verdicts |
| `pseb/` | PSEB |
| `envs/algebra_subset/` | Lean project used for kernel checks |

## Setup

```bash
git lfs install && git lfs pull
python -m venv v2env && source v2env/bin/activate
pip install -r requirements.txt
export PYTORCH_ENABLE_MPS_FALLBACK=1   # Apple Silicon only
```

Kernel-verified experiments also need the Lean toolchain and Mathlib revision
pinned in `envs/algebra_subset/` (`lake env lean` must work there).
[REPRODUCIBILITY.md](REPRODUCIBILITY.md) lists the command behind each result
in the paper.

## License

MIT, see [LICENSE](LICENSE).
