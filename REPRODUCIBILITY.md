# ProofFilter — paper-claim ↔ code reproducibility map

Paper: `paper/main_6page.tex` (LLNCS). Every row below was re-run on this
machine (`source v2env/bin/activate && export PYTORCH_ENABLE_MPS_FALLBACK=1
&& python -m evals.<script>` from the repo root). Kernel-verified rows need
a working `lake env lean` in `envs/algebra_subset/`.

## Abstract / Table 1 / Fig. 1 — replay audit (Sec. 3.1)

| Claim | Script | Result |
|---|---|---|
| Baseline (first-4) 12.7% ± 2.1 | `evals/deepseek_replay_audit.py`, `REPLAY_SEED=0,1` | seed0 11.2%, seed1 14.2% (mean 12.7, SD 2.1) |
| Symbolic-only 14.2% ± 1.3 | same | seed0 13.2%, seed1 15.1% |
| V5 scorer only (no guard) 71.8% ± 0.4, 89.7% recall | `evals/ablate_replay_selection.py` | seed0 71.5%/89.7%, seed1 72.1%/89.7% |
| ProofFilter (V5+CCP, full pipeline) 55.6% ± 0.8, 64.4% recall | same scripts | seed0 55.0%/64.2%, seed1 56.2%/64.6% |
| Oracle ceiling 79.0% | `evals/deepseek_replay_audit.py` (direct verify) | both seeds |
| CCP identical to plain top-4 on all 876 theorem-seeds | `evals/ablate_replay_selection.py` (`guard_scorer_top4` row) | 438/438 agreement, both seeds |

**Deployment recommendation, not just a number:** the scorer-only row
outperforms the full guard+scorer+CCP pipeline by ~16 percentage points
on this pool. We recommend deploying the scorer+CCP without the guard on
realistic pools of this kind; the guard trades that quality for a
measured 6.4x wall-clock speedup (Sec. 3.4) and is worth it only when
kernel budget, not solve rate, is the binding constraint, or on noisier
pools where it earns back more than it costs (Tables 2–3).

`evals/ablate_replay_selection.py` rebuilds the exact replay pools and
**aborts instead of printing numbers** if its baseline/symbolic-only/CCP
reference rows don't reproduce the logged seed-0/1 figures exactly — the
fidelity check that makes its new rows (scorer-only, plain-top-4)
trustworthy. Cached kernel verdicts: `logs/deepseek_replay_state.json`.

The replay audit is currently two-seed; a five-seed loop died after two,
and each additional seed re-verifies on the order of a thousand new
(statement, candidate) pairs through the real kernel at ~160 ms each, so
further seeds were not attempted rather than silently assumed to agree.

## Table 2 — kernel-verified selection, N=241 (Sec. 3.2)

`evals/kernel_verified_eval.py` / `evals/kernel_verified_eval_multiseed.py`,
30 candidates/theorem, W=4, 5 seeds, real `lake env lean`:

| Config | Solve rate |
|---|---:|
| Baseline (first-k) | 10.0% ± 1.0 |
| Symbolic-only | 13.9% ± 0.9 |
| ProofFilter (V5+CCP) | 13.6% ± 0.3 |
| ProofFilter (V9-v4+CCP) | 16.8% ± 0.5 |

Oracle ceiling 28.2% (68/241). Cache: `logs/kernel_eval_state.json`.

## Table 3 — path survival under adversarial noise, N=438 (Sec. 3.3)

`evals/prover_loop_seeded.py` (baseline/symbolic-only/V5+CCP) and
`evals/eval_v9_v3_survival.py` (adds the V9 lineage, including V9-v4),
D=4, W=4, 1:30 SNR, 5 seeds:

| Config | Step-1 recovery | Depth-4 survival |
|---|---:|---:|
| Baseline (first-k) | 13.5% ± 1.7 | 0.1% ± 0.1 |
| Symbolic-only | 19.1% ± 2.7 | 0.7% ± 0.3 |
| ProofFilter (V5+CCP) | 83.9% ± 0.6 | 39.5% ± 1.1 |
| ProofFilter (V9-v4+CCP) | 88.3% ± 0.6 | 57.5% ± 0.8 |

Depth-8 / beam-width claims (22.1% survival at depth 8 under 1:50 SNR;
47.4%→76.6% at W=4→8): `evals/prover_loop_seeded.py` with `HARD_NOISE=1`
and the corresponding `DEPTH`/`BEAM_W` env overrides.

## Section 3.4 — cost

| Claim | Script |
|---|---|
| Guard 0.021 ms/candidate; symbolic-only barely moves solve rate | `evals/measure_kernel_latency.py` |
| Scorer ~4.5 ms/candidate (0.071 encode + 4.468 forward + 0.006 lexical prior); ~160 ms/kernel call; 86.7% pruned, 7.5x fewer kernel calls, 6.4x wall-clock speedup | `evals/measure_selection_cost.py` |

## Section 2 — pipeline components

| Claim | Script |
|---|---|
| Guard: 91.5% valid recall, 74.6% corrupted rejection, 0.021 ms/candidate | `evals/eval_fast_symbolic_large.py` (1,500 valid + 1,500 corrupted real `state_before`/`tactic` Mathlib pairs) |
| Scorer trained on 303,227 Mathlib pairs | `logs/train.log` |
| 2-layer segment-aware (89.3%/10.8%) vs 4-layer plain-concat (60.3%/41.8%) cross-encoder comparison | `evals/eval_cross_massive_final.py` |
| CCP's selection is identical to plain top-4 under the paper's fixed W=4 beam (a measured, not assumed, no-op) | `evals/ablate_replay_selection.py` (`guard_scorer_top4` row, 876/876 agreement) |
| Hard-negative inversion (APRIL negatives make the refined scorer rank ground truth below junk) and its repair via target-distribution mining | `training/mine_hard_negatives_v3.py` → `training/finetune_v9_v3.py` (domain-matched negatives fix the inversion) → `training/mine_hard_negatives_v4.py` → `training/finetune_v9_v4.py` (compounds into V9-v4, the paper's hard-negative-refined scorer) |

None of the guard, the cross-encoder scorer, or CCP is individually novel;
what the code above actually demonstrates is the stage-by-stage
accounting (which component helps, which doesn't, and why) and the
hard-negative inversion failure mode, not the pipeline components
themselves.

## Section 4 — limitations

| Claim | Script |
|---|---|
| V9-v4 trails V5+CCP on the replay audit (50.9%/51.1% vs 55.0%/56.2%) | `evals/ablate_replay_selection.py` seed-by-seed rows |
| `positivity` top-ranked on 45% of 244 statements yet solves none; `omega`/`nlinarith`/`simp` never top-1 despite solving dozens | `evals/diagnose_tactic_bias.py` |
| Debiasing fine-tune (v9_v5) inconclusive, 9/10 on a 10-theorem pilot | `training/mine_hard_negatives_v5.py` → `training/finetune_v9_v5.py`, checkpoint `models/massive_neural_filter_v9_v5.pth` |
| Guard drops the gold candidate on ~28% of replay theorems where the scorer alone ranks it top-4; 8.5% false-rejection rate on Mathlib pairs | `evals/ablate_replay_selection.py`; `evals/eval_fast_symbolic_large.py` (100% − 91.5% valid recall) |
| Lexical prior ρ gameable: goal-echo outranks ground truth 22%→65% (ρ=0→0.5); fake-lemma copy 10%→35% | `evals/ablate_lexical_prior.py` |
| 21% oracle shortfall (92/438 released proofs no longer verify under our pinned Mathlib) is concentrated in longer, harder proofs: failing proofs average 114.6 lines vs. 44.5 for passing ones (statements average 112 vs. 83 characters), skewed toward harder competition problems (e.g. AIME) | ad hoc analysis of `logs/deepseek_replay_state.json` against `data/minif2f_deepseek_proofs.json`; not a standalone script, reproduced by hashing each theorem's (statement, proof) pair with `evals/deepseek_replay_audit.py::key_of` and partitioning on the cached verdict |

## What is *not* yet done

Closing the loop with a live generator (querying an LLM live rather than
replaying released proofs) is the paper's stated next step, not a
completed experiment. The harness for it, `evals/live_generator_audit.py`,
is cached/resumable and needs `OPENAI_API_KEY`.

A third replay-audit seed (`REPLAY_SEED=2`) was being collected at the
time of this writing to strengthen the two-seed result above; if it
completes and agrees with seeds 0–1 within the reported standard
deviations, Table 1 and the caveat text will be updated to a three-seed
mean. Until then, the paper reports two seeds honestly rather than a
partially-collected third.

## Repo pruning (2026-09-29)

The repo was pruned to keep exactly what the current paper cites or what
a cited script transitively depends on to run (imports, checkpoint
lineage, input data). Removed: superseded paper drafts (`cicm_6page.tex`,
`short_paper.tex`), ~30 earlier eval/training scripts from before the
current pipeline and evaluation protocol were settled (their numbers were
superseded by the scripts listed above, not lost — see git history), the
`plots/`, `legacy/`, `docs/` directories, unused Lean environments under
`envs/`, and dataset/checkpoint files nothing in the kept code path reads.
Every kept Python module was import-checked after pruning.
