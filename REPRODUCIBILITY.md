# Reproducibility map: every paper claim, where it comes from

This file answers one question for every number in the paper
(`paper/main.tex`): **which script produced it, and can you get the
same number again?** Every row below was actually re-run on this machine:

```bash
source v2env/bin/activate
export PYTORCH_ENABLE_MPS_FALLBACK=1
python -m evals.<script>
```

A few quick terms used throughout, in case they're not familiar:
- **"seed"** — a random starting point. Running the same experiment with
  a different seed shuffles things differently; if the result barely
  changes across seeds, it's not a fluke.
- **"± SD"** — the result's average across seeds, plus or minus how much
  it wobbled (standard deviation). Small wobble = the number is stable.
- **"oracle ceiling"** — the best any selector could possibly do on a
  given test, used as a sanity-check upper bound.
- **"kernel-verified"** — the result was checked by actually running it
  through Lean's real proof checker, not estimated or simulated. Rows
  marked this way need a working Lean 4 + Mathlib install (`lake env
  lean` must succeed from `envs/algebra_subset/`).

## Table 1 / Figure 1 — the headline replay test

We took 438 real competition-math problems that DeepSeek-Prover-V2 (an
existing AI prover) had already proven, mixed each correct proof in with
realistic wrong ones, and asked each version of our pipeline to pick the
best 4 candidates. Every pick was checked by real Lean.

| What we claim | Script | What we actually measured |
|---|---|---|
| Picking the first 4 candidates with no ranking solves 12.1% ± 1.8 | `evals/deepseek_replay_audit.py`, `REPLAY_SEED=0,1,2` | seed0 11.2%, seed1 14.2%, seed2 11.0% |
| Adding only the rule-based filter: 14.4% ± 1.0 | same | seed0 13.2%, seed1 15.1%, seed2 14.8% |
| The neural scorer alone (no rule-based filter): 71.8% ± 0.3, keeps the real proof in its top 4 89.6% of the time | `evals/ablate_replay_selection.py` | seed0 71.5%/89.7%, seed1 72.1%/89.7%, seed2 71.9%/89.5% |
| Full pipeline (rule-based filter + scorer + adaptive cutoff): 55.8% ± 0.7 | same scripts | seed0 55.0%/64.2%, seed1 56.2%/64.6%, seed2 56.2%/65.1% |
| Best possible score on this test (oracle ceiling): 79.0% | `evals/deepseek_replay_audit.py` | same all three seeds |
| The adaptive cutoff never changed anything: it picked the exact same candidates as a plain fixed-top-4 rule on all 1,314 theorem/seed combinations tested | `evals/ablate_replay_selection.py` (`guard_scorer_top4` row) | 438/438 agreement, each of 3 seeds |

**What this means for using the code:** the scorer by itself beats the
full pipeline by ~16 points. If you're deploying this on a similar
realistic pool, use the scorer and the adaptive cutoff, and leave the
rule-based filter out — it only earns its keep when you specifically
need the 6.3x speed-up (see Section 3.4 below) more than you need the
extra correct proofs it throws away.

`evals/ablate_replay_selection.py` double-checks itself: before trusting
any new number it produces, it first re-derives the baseline/filter-only/
cutoff rows above and refuses to print anything if those don't match the
logged seed-0/1 numbers exactly. Results are cached in
`logs/deepseek_replay_state.json` so re-running doesn't redo Lean checks
it's already done.

This test currently has three seeds, not more. A run meant to go to five
seeds stopped after three (each extra seed means re-checking roughly a
thousand new candidates through real Lean at ~160ms each), so we're
reporting three honestly rather than guessing what a fourth or fifth
would show. All three agree closely with each other — the scorer-only
number in particular was 71.5%, 72.1%, and 71.9%, seed by seed.

## Table 2 — a second, independent test (241 problems)

Same idea as above, but on a different, independent set of 241 problems,
30 candidates each, picking the best 4, averaged over 5 random seeds:

| Setup | Solve rate |
|---|---:|
| First 4, no ranking | 10.0% ± 1.0 |
| Rule-based filter only | 13.4% ± 1.2 |
| Full pipeline (base scorer) | 12.8% ± 0.3 |
| Full pipeline (hardened scorer) | 17.8% ± 0.3 |

Best possible score here: 28.2% (68 of 241 problems).
Script: `evals/kernel_verified_eval_multiseed.py` (now includes the
hardened-scorer row by default). Cache: `logs/kernel_eval_state.json`.

**2026-10-04 update:** these numbers (and the hardened scorer's own
weights) were refreshed after a code-release audit found the hardened
scorer's hard-negative mining had trained on the same 438-theorem corpus
Table 3 evaluates on — see Table 3's note below for the full story. The
base-scorer row also moved slightly (13.6%→12.8%) because an unrelated
guard rewrite from 2026-09-29 (`fcd6285`) hadn't been re-propagated into
this cached figure until now; this re-run reflects the current, correct
guard code.

## Table 3 — does it still work when most of the pool is noise?

**Train/test leakage fix (2026-10-04):** the hardened scorer's
hard-negative mining (`training/mine_hard_negatives_v4.py`) drew its
negatives from the same 438-theorem DeepSeek/miniF2F corpus this table
evaluates survival on — the model was fine-tuned on (a subset of) the
very theorems it was then "tested" on, so the old numbers below weren't a
clean held-out result. Fixed by splitting the 438 theorems once,
deterministically, into 351 used for mining and 87 held out
(`logs/holdout_theorems_v4.json`); the hardened scorer was retrained on
mining restricted to the 351, and every row below — not just the
hardened scorer's — is now computed on the same 87 held-out theorems for
a fair, like-for-like comparison:

87 held-out problems, each proof step surrounded by 30 noisy or wrong
alternatives, searching 4 steps deep, 5 seeds:

| Setup | Gets the right first step | Still on the right path after 4 steps |
|---|---:|---:|
| First 4, no ranking | 12.9% ± 4.3 | 0.0% ± 0.0 |
| Rule-based filter only | 19.3% ± 3.5 | 0.0% ± 0.0 |
| Full pipeline (base scorer) | 83.2% ± 1.0 | 35.6% ± 3.8 |
| Full pipeline (hardened scorer) | 92.4% ± 1.9 | 53.1% ± 1.7 |

The hardened scorer still beats the base scorer on this honest,
held-out split — the earlier leakage didn't manufacture the effect, but
the old N=438 numbers shouldn't be cited as a clean result.

Scripts: `evals/prover_loop_seeded.py`, `evals/eval_v9_v3_survival.py`
(`HOLDOUT_ONLY=1` restricts to the 87 held-out theorems),
`training/mine_hard_negatives_v4.py` (now theorem-split-aware).
Deeper/wider search variants (22.1% survival 8 steps deep under harsher
noise; 47.4% → 76.6% when doubling how many candidates are kept at each
step) come from the same script with `HARD_NOISE=1` and the `DEPTH`/
`BEAM_W` settings changed.

## How much does all this cost?

| What we claim | Script |
|---|---|
| The rule-based filter takes 0.021 ms per single tactic step (about 1.1 ms on the whole-proof candidates of the replay pools) and barely changes the solve rate by itself | `evals/ablate_pipeline_stages.py` (`logs/ablation.log`); `evals/measure_selection_cost.py` |
| On the replay pools the neural scorer takes about 6.2 ms per surviving candidate (4.1 ms/candidate amortized with the guard); one real Lean check takes about 160 ms; the pipeline throws out 86.7% of candidates before they reach Lean, meaning 7.5x fewer Lean checks and a 6.3x faster pipeline overall | `COST_MODEL=v5 python -m evals.measure_selection_cost` (`logs/selection_cost.json`) |

## How the three pieces were built and checked individually

| What we claim | Script |
|---|---|
| The rule-based filter lets through 91.5% of genuinely correct steps and rejects 74.6% of broken ones, at 0.021 ms each | `evals/eval_fast_symbolic_large.py` (tested on 1,500 real correct steps and 1,500 corrupted versions of them) |
| The scorer was trained on 303,227 real Mathlib proof steps | `logs/train.log` |
| Our 2-layer scorer design beats a bulkier 4-layer alternative on the balance of recall vs. rejecting bad guesses (recall/hallucination-block 89.3%/11.6% vs. 61.8%/39.3%) | `evals/eval_cross_massive_final.py` (`logs/cross_vs_dual.log`) |
| 23.0% of tactic tokens are UNK on the training data, 19.4% on the replay steps | `evals/measure_unk_rate.py` (`logs/unk_rate.json`) |
| Tables 3-4 and the tactic-bias probe, as run | `logs/kernel_verified_multiseed.log`, `logs/survival_holdout87.log`, `logs/tactic_bias.log` |
| The adaptive cutoff makes no difference under our fixed budget — we checked candidate by candidate rather than assuming it | `evals/ablate_replay_selection.py` (876/876 agreement) |
| An early attempt to harden the scorer against plausible-but-wrong guesses backfired and made it rank correct proofs *below* random junk; mining training examples from the right kind of source instead fixed it | `training/mine_hard_negatives_v3.py` → `finetune_v9_v3.py` (the fix) → `mine_hard_negatives_v4.py` → `finetune_v9_v4.py` (the version used in Tables 2–3; as of 2026-10-04, mining is restricted to a 351-theorem train split so the held-out 87 used for Table 3 are never seen in training — see Table 3's note) |

Worth repeating: none of the filter, the scorer, or the cutoff is a new
idea by itself. What this project actually contributes is the testing
method (replaying a real prover's real output instead of synthetic
noise) and what a careful breakdown of a real pipeline reveals — both the
rule-based filter's quality-for-speed trade-off and the hard-negative
mistake above.

## Known limitations

| What we found | Script |
|---|---|
| The hardened scorer actually does *worse* than the base scorer on the headline replay test (50.5%/53.7%/54.1% vs. 55.0%/56.2%/56.2%) | `evals/ablate_replay_selection.py` / `evals/deepseek_replay_audit.py` (`REPLAY_CONFIGS=ccp_v9_v4`) seed-by-seed rows |
| The hardened scorer ranks `linarith` first on 97.1% of 244 statements, yet it solves only 23 of them; meanwhile `nlinarith`, `norm_num`, and `aesop` each solve 26-32 statements on their own but are never ranked first — it's learned to prefer certain tactic names over actually checking whether they fit | `evals/diagnose_tactic_bias.py` |
| An attempt to fix that preference bias was inconclusive (9 out of 10 on a tiny pilot test, no better than before) | `training/mine_hard_negatives_v5.py` → `finetune_v9_v5.py` |
| The rule-based filter throws away the correct proof on about 28% of replay problems where the scorer alone would have kept it; it misjudges real Mathlib steps 8.5% of the time | `evals/ablate_replay_selection.py`; `evals/eval_fast_symbolic_large.py` |
| A cheap shortcut in the scorer (rewarding word-overlap with the goal) can be gamed: simply echoing goal words back fools it 22%→65% of the time depending on how much weight the shortcut gets | `evals/ablate_lexical_prior.py` |
| 21% of the "ground truth" proofs we started from no longer check out under our pinned version of Mathlib. This isn't random: the proofs that fail average 114.6 lines long vs. 44.5 for the ones that still work (and their statements are longer too), and they skew toward harder competition problems | hashed each problem's (statement, proof) pair the same way `evals/deepseek_replay_audit.py` does, then checked it against the cached Lean results in `logs/deepseek_replay_state.json` |

## What we haven't done yet

Testing against a *live* AI model instead of replaying an existing one's
output is the natural next step, and we're not pretending otherwise —
the code for it (`evals/live_generator_audit.py`) exists and resumes
where it left off, but it needs an `OPENAI_API_KEY` and hasn't been run
for the numbers in this paper.

A third seed (seed 2) for the headline replay test was added on
2026-10-03 to strengthen the original two-seed result, re-verified
through the real Lean kernel rather than estimated. It agreed closely
with seeds 0–1 (scorer-only: 71.5%, 72.1%, 71.9%), so the paper's Table 1
and every derived number now report the three-seed mean.

## Why the repo looks the way it does

Everything not needed to reproduce a paper claim was deleted on
2026-09-29: superseded paper drafts, about 30 earlier experiment scripts
from before the current method was settled (their numbers live on in git
history, not lost, just superseded), old plotting and legacy folders, Lean
projects nothing here uses, and data files nothing here reads. Every
Python file that's left was checked to actually import cleanly after the
cleanup.
