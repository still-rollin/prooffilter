# ProofFilter

## What this is, in plain terms

A theorem prover is a program that tries to prove math statements by
guessing proof steps ("tactics") and checking each guess against Lean, a
strict, unforgiving verifier. Most guesses are wrong. Checking a wrong
guess still costs time, so the real bottleneck isn't coming up with
guesses — it's deciding which of them are even worth checking.

**ProofFilter is that decision layer.** It sits between whatever is
generating guesses (an AI model, a search algorithm, anything) and Lean's
checker, and its only job is to rank the guesses so the good ones get
checked first. It does this in three cheap steps:

1. **A rule-based filter** throws out obviously broken guesses (typos,
   placeholder text, nonsense) in about 0.02 milliseconds — no AI, just
   fixed rules.
2. **A small neural network** (about 7 million parameters — tiny by
   today's standards) reads the proof state and each surviving guess
   together and scores how likely the guess is to work, in about 4.5
   milliseconds.
3. **An adaptive cutoff** decides how many of the top-scored guesses to
   actually send to Lean, based on how confident the network is.

## What we found

We tested this on real proofs: we took proofs a strong existing AI prover
(DeepSeek-Prover-V2) had already written for 438 competition math
problems, mixed each one in with realistic wrong answers (full proofs
taken from *other* problems — not random junk), and asked: can our
ranking layer still pick out the right one? Every answer was checked by
the actual Lean verifier, not guessed.

Result: a system taking the first 4 guesses in no particular order solves
12.1% of problems. Our ranking layer, picking the best 4 out of the same
pile, solves **71.8%** — a 5.9x improvement, using exactly as many
checks against Lean as before. (Numbers are a mean over 3 independent
random seeds; all three land within half a point of each other.)

**A twist worth knowing about:** step 1 (the rule-based filter) actually
*hurts* on this benchmark. Adding it on top of the neural network drops
the solve rate from 71.8% to 55.6%, because it throws out some correct
guesses along with the broken ones. It does make things 6.4x faster,
though. So: **use the neural network and the adaptive cutoff, skip the
rule-based filter, unless you specifically need the speed.** Step 3 (the
adaptive cutoff), meanwhile, turned out to make no difference at all in
our tests — we checked, candidate by candidate, and it always behaved
identically to a simple fixed cutoff. We built it for cases outside our
tests where it should matter, and we're reporting honestly that it
didn't matter here.

None of these three pieces is a new idea on its own. What's actually new
is the way we tested it (replaying a real prover's real output instead of
synthetic noise) and what the test revealed, including a mistake we made
along the way: an early attempt to fine-tune the network on hard examples
backfired and made it rank correct proofs *below* wrong ones. We describe
what caused that and how we partly fixed it.

The full writeup, with all the caveats and exact numbers, is the paper:
[`paper/main_6page.tex`](paper/main_6page.tex) /
[`paper/main_6page.pdf`](paper/main_6page.pdf).

## Repo layout

| Path | What's in it |
|------|----------|
| `prooffilter/` | The actual filter code: `fast_symbolic_filter.py` (step 1, the rule-based filter), `lightweight_dual_encoder.py` (step 2, the neural scorer), `lightweight_cross_encoder.py` (an alternative scorer we compared against and didn't use), `device.py` |
| `evals/` | Every experiment in the paper, runnable as `python -m evals.<name>` |
| `training/` | The scripts that trained the neural scorer's later versions |
| `models/` | The trained neural network files (checkpoints) and vocabulary |
| `data/` | The two datasets the code actually uses: the competition-math problem statements, and DeepSeek-Prover-V2's released proofs |
| `datasets/` | Training examples used to harden the scorer against plausible-but-wrong guesses |
| `backend/raw/mathlib_massive_all.json` | The large dataset (303,227 examples) the scorer was originally trained on |
| `paper/` | The paper itself: source, figures, compiled PDF |
| `logs/` | Saved results so re-running an experiment doesn't redo already-verified Lean checks |
| `envs/algebra_subset/` | The Lean + Mathlib setup that the real verifier runs in |

## Running the experiments yourself

```bash
source v2env/bin/activate            # torch, pandas; or pip install -r requirements.txt
export PYTORCH_ENABLE_MPS_FALLBACK=1 # needed on Apple Silicon

# Step 1 alone: how good is the rule-based filter on its own?
python -m evals.eval_fast_symbolic_large

# The headline result: 12.7% -> 71.8% (Table 1 / Figure 1 in the paper)
python -m evals.deepseek_replay_audit

# Breaks the pipeline into its 3 steps to show which one is doing the work
# (this is where we found the rule-based filter hurts quality)
python -m evals.ablate_replay_selection

# Checks whether the scorer is biased toward specific tactic names
python -m evals.diagnose_tactic_bias

# A second, independent test set verified against real Lean (Table 2)
python -m evals.kernel_verified_eval_multiseed

# How well the pipeline survives when most of the pool is noise (Table 3)
python -m evals.prover_loop_seeded
python -m evals.eval_v9_v3_survival

# How much time each step actually costs
python -m evals.measure_kernel_latency
python -m evals.measure_selection_cost

# Shows how a simple shortcut in the scorer can be gamed
python -m evals.ablate_lexical_prior
```

Anything that says "kernel-verified" needs a working Lean 4 + Mathlib
install (`lake env lean` must succeed from `envs/algebra_subset/`).
`evals/live_generator_audit.py` needs an `OPENAI_API_KEY` and is the one
experiment we haven't run yet — querying a live AI model instead of
replaying an existing one is the natural next step, not something we're
claiming to have already done.

## Requirements

Python 3.10+ (3.11 tested), PyTorch 2.1 or newer, pandas, numpy; Lean 4 +
Mathlib for the kernel-verified experiments. See `requirements.txt`.

Want the exact result-by-result mapping, with every number traced back to
the script and log that produced it? See
[REPRODUCIBILITY.md](REPRODUCIBILITY.md).
