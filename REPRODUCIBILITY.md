# Reproducibility

Commands run from the repository root (PSEB commands from `pseb/`). Table and
section numbers refer to the journal version of the paper. Kernel-verified
scripts need `lake env lean` to work in `envs/algebra_subset/`; their verdicts
are cached in `logs/*_state.json`, so cached runs make no kernel calls.

## ProofFilter

| Result | Command | Output |
|---|---|---|
| Table II, rows First-4, Guard only, Oracle | `REPLAY_SEED={0,1,2} REPLAY_CONFIGS=baseline,symbolic_only,ccp_v5 python -m evals.deepseek_replay_audit` | `logs/deepseek_replay_state.json` |
| Table II, rows ProofFilter, ProofFilter+Guard | `ABLATE_SEEDS=0,1,2 python -m evals.ablate_replay_selection` (`scorer_only_v5`, `ccp_v5`) | `logs/ablate_replay_selection.json` |
| Table III, solve rate | `python -m evals.kernel_verified_eval_multiseed` (`baseline`, `symbolic_only`, `ccp_v5`) | `logs/kernel_verified_multiseed.log` |
| Table III, step-1 recovery and depth-4 survival | `HOLDOUT_ONLY=1 python -m evals.eval_v9_v3_survival` (`baseline`, `symbolic_only`, `ccp_v5`) | `logs/survival_holdout87.log` |
| Sec. IV-C, selection cost | `COST_MODEL=v5 python -m evals.measure_selection_cost` | `logs/selection_cost.json` |
| Sec. IV-C, kernel latency | `python -m evals.measure_kernel_latency` | `logs/kernel_latency.json` |
| Sec. III, guard on 1,500 valid and 1,500 corrupted steps | `python -m evals.eval_fast_symbolic_large` | `logs/guard_eval.log` |
| Sec. III, 4-layer model comparison | `python -m evals.eval_cross_massive_final` | `logs/cross_vs_dual.log` |

The guard figures printed in the paper (91.5% / 74.6%) are from
`logs/guard_19rule_fixed.log`, produced before the sample order was made
deterministic; the current script gives 92.9% / 73.3% on every run.

## PSEB

| Result | Command | Output |
|---|---|---|
| Corpus statistics | `python pseb_audit_trace.py` | `results/pseb_trace_audit.json` |
| Table IV, task sizes | `python pseb_tasks.py ../backend/raw/mathlib_massive_all.json tasks_full` | `tasks_full/manifest.json` |
| Table V, T1–T3 | `python pseb_baselines.py --tasks-dir tasks_full --tasks t1,t2,t3,t4,t5,t7` | `results/baseline_results.json` |
| Table V, T6 | `python pseb_baselines.py --tasks-dir tasks_full --tasks t6` | `results/baseline_t6.json` |
| Table V, T8 | `python pseb_t8_baseline.py --tasks-dir tasks_full` | `results/t8_baseline.json` |
| Table V, ReProver T1 | `python pseb_reprover_baseline.py --tasks-dir tasks_full --trace ../backend/raw/mathlib_massive_all.json --candidate-text tracestmt` | `results/reprover_t1.json` |
| Table V, ReProver T8 | `python pseb_reprover_eval.py --tasks-dir tasks_full --tasks t8 --sample 0` | `results/reprover_t8.json` |
| Table VI | `python pseb_t7_suite.py --trace ../backend/raw/mathlib_massive_all.json --n 1000 --seed 0` | `results/t7_suite_seed0.json` |
| Table VI, ReProver | `python pseb_reprover_eval.py --tasks-dir tasks_full --tasks t7 --t7-dir <pseb_t7_suite.py --dump-dir output>` | `results/reprover_t7_t8.json` |
| Sec. V-B, leakage under the file-level split | `python pseb_leakage.py --trace ../backend/raw/mathlib_massive_all.json` | `results/leakage_pseb.json` |
| Sec. V-C, bootstrap intervals | `python pseb_bootstrap.py results/baseline_seed1.json results/baseline_seed2.json --out results/bootstrap_seed12.json` | `results/bootstrap_seed12.json` |

The comparison with LeanDojo annotations in Sec. V-B (precision, recall and
random-split leakage) is not yet included in this repository.
