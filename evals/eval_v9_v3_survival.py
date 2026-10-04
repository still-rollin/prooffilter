"""Downstream check: does V9-v3 (mine_hard_negatives_v3.py + finetune_v9_v3.py,
domain-matched DeepSeek cross-theorem hard negatives instead of APRIL's
Mathlib-native short tactics) beat V5 on ground-truth path survival on the
N=438 hard-noise set -- the actual target of the domain-shift fix.

Reuses evals.prover_loop_seeded's exact harness (same candidates, same seeds,
same hard-noise mode) and adds massive_neural_filter_v9_v3.pth as a scorer,
alongside v5 / v9_orig / v9_v2 for a full comparison.

Usage:  PYTORCH_ENABLE_MPS_FALLBACK=1 python -m evals.eval_v9_v3_survival
"""
import json
import os
import statistics

from evals.prover_loop_seeded import (
    VOCAB_FILE, DATA_FILE, SEEDS, Scorer, run_seed,
)

MODELS = {
    "v5": "models/massive_neural_filter.pth",
    "v9_orig": "models/massive_neural_filter_v9_elite.pth",
    "v9_v2": "models/massive_neural_filter_v9_v2.pth",
    "v9_v3": "models/massive_neural_filter_v9_v3.pth",
    "v9_v4": "models/massive_neural_filter_v9_v4.pth",
}


def main():
    with open(VOCAB_FILE) as f:
        vocab = json.load(f)
    theorems = [t for t in json.load(open(DATA_FILE)) if t.get("proof", "").strip()]
    # HOLDOUT_ONLY restricts to the theorems NOT used by
    # training.mine_hard_negatives_v4 (logs/holdout_theorems_v4.json), so
    # V9-v4's reported survival number is a genuine held-out result rather
    # than overlapping its own hard-negative training corpus (code-release
    # audit fix, 2026-10-04). Default off for backward compatibility with
    # other callers of this script/file.
    if os.environ.get("HOLDOUT_ONLY", "0") == "1":
        with open("logs/holdout_theorems_v4.json") as f:
            holdout_names = set(json.load(f)["holdout_names"])
        before = len(theorems)
        theorems = [t for t in theorems if t["name"] in holdout_names]
        print(f"HOLDOUT_ONLY=1: restricted {before} -> {len(theorems)} theorems "
              f"(held out from V9-v4's hard-negative mining)")
    hard = os.environ.get("HARD_NOISE", "1") == "1"
    pool = [st for t in theorems for st in (t.get("steps") or t["proof"].split("\n"))] if hard else None
    print(f"Theorems: N={len(theorems)} | seeds={SEEDS} | hard_noise={hard}")

    scorers = {v: Scorer(p, vocab) for v, p in MODELS.items()}
    configs = [
        ("baseline", None), ("ccp_v5", "v5"), ("ccp_v9_orig", "v9_orig"),
        ("ccp_v9_v2", "v9_v2"), ("ccp_v9_v3", "v9_v3"), ("ccp_v9_v4", "v9_v4"),
    ]

    print(f"\n{'config':<14} | {'step-1 recovery':<18} | {'survival@4':<18} | nodes/thm")
    print("-" * 72)
    for mode_name, mv in configs:
        select_mode = "ccp_v5" if mode_name != "baseline" else "baseline"
        rows = [run_seed(theorems, select_mode, scorers.get(mv), s, pool) for s in SEEDS]
        s1 = [r[0] for r in rows]; s4 = [r[1] for r in rows]; nd = [r[2] for r in rows]
        fmt = lambda xs: f"{statistics.mean(xs):5.1f} +/- {statistics.stdev(xs):4.1f}"
        print(f"{mode_name:<14} | {fmt(s1):<18} | {fmt(s4):<18} | {statistics.mean(nd):.1f}")


if __name__ == "__main__":
    main()
