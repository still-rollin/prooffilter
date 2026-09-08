"""Downstream check: does the V9-v2 retrain (mine_hard_negatives_v2.py +
finetune_v9_v2.py, fixing the length confound in the original APRIL hard-negative
mining) actually improve ground-truth path survival on the N=438 hard-noise set,
compared to the original (buggy) V9?

Reuses evals.prover_loop_seeded's exact harness (same candidates, same seeds,
same hard-noise mode) and just adds massive_neural_filter_v9_v2.pth as a scorer.

Usage:  PYTORCH_ENABLE_MPS_FALLBACK=1 python -m evals.eval_v9_v2_survival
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
}


def main():
    with open(VOCAB_FILE) as f:
        vocab = json.load(f)
    theorems = [t for t in json.load(open(DATA_FILE)) if t.get("proof", "").strip()]
    hard = os.environ.get("HARD_NOISE", "1") == "1"
    pool = [st for t in theorems for st in (t.get("steps") or t["proof"].split("\n"))] if hard else None
    print(f"Theorems: N={len(theorems)} | seeds={SEEDS} | hard_noise={hard}")

    scorers = {v: Scorer(p, vocab) for v, p in MODELS.items()}
    configs = [("baseline", None), ("ccp_v5", "v5"), ("ccp_v9_orig", "v9_orig"), ("ccp_v9_v2", "v9_v2")]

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
