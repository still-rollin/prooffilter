"""Tactic preference of the V9-v4 scorer on miniF2F statements.

Scores 8 generic closing tactics per statement and checks each with the Lean
4 kernel. Prints, per tactic, how often it is ranked first and how many
statements it closes. Output is printed only (saved run: logs/tactic_bias.log).

Usage:  python -m evals.diagnose_tactic_bias
"""
import json
import sys

sys.path.insert(0, ".")

import pandas as pd

from evals.kernel_verified_eval import CSV_FILE, VOCAB_FILE, MODELS, Scorer, run_batch

# The 8 tactics from evals/kernel_verified_eval.py's PLAUSIBLE pool --
# the exact set the bias was diagnosed on.
CLOSERS = ["nlinarith", "norm_num", "ring_nf", "omega",
           "linarith", "simp", "positivity", "aesop"]
N_STATEMENTS = 244


def main():
    df = pd.read_csv(CSV_FILE)
    statements = df["Full_Statement"].tolist()[:N_STATEMENTS]
    print(f"Diagnosing on {len(statements)} statements x {len(CLOSERS)} closers "
          f"= {len(statements) * len(CLOSERS)} pairs")
    with open(VOCAB_FILE) as f:
        vocab = json.load(f)
    scorer = Scorer(MODELS["v9_v4"], vocab)

    # Raw neural scores (what the checkpoint itself learned, before the
    # lexical prior -- the bias lives in the checkpoint, not in rho).
    neural = {}
    for i, stmt in enumerate(statements):
        for c in CLOSERS:
            try:
                s, _rho = scorer.score_parts(stmt, c)
            except AttributeError:
                s = float(scorer.score(stmt, c))
            neural[(i, c)] = float(s)
        if (i + 1) % 50 == 0:
            print(f"  scored {i + 1}/{len(statements)} statements...")

    todo = [(f"{i}|||{c}", stmt, c)
            for i, stmt in enumerate(statements) for c in CLOSERS]
    print(f"Submitting {len(todo)} (statement, closer) pairs to the real Lean 4 kernel...")
    verdicts = run_batch(todo)

    top1 = {c: 0 for c in CLOSERS}
    solves = {c: 0 for c in CLOSERS}
    s_given_solve = {c: [] for c in CLOSERS}
    s_given_fail = {c: [] for c in CLOSERS}
    for i, stmt in enumerate(statements):
        ranked = sorted(CLOSERS, key=lambda c: neural[(i, c)], reverse=True)
        top1[ranked[0]] += 1
        for c in CLOSERS:
            if verdicts.get(f"{i}|||{c}", False):
                solves[c] += 1
                s_given_solve[c].append(neural[(i, c)])
            else:
                s_given_fail[c].append(neural[(i, c)])

    n = len(statements)
    print(f"\n{'tactic':<12} {'top-1 share':>10} {'solves':>7} "
          f"{'mean s|solve':>12} {'mean s|fail':>11}")
    print("-" * 58)
    for c in sorted(CLOSERS, key=lambda c: -top1[c]):
        ms = (sum(s_given_solve[c]) / len(s_given_solve[c])
              if s_given_solve[c] else float("nan"))
        mf = (sum(s_given_fail[c]) / len(s_given_fail[c])
              if s_given_fail[c] else float("nan"))
        print(f"{c:<12} {100 * top1[c] / n:9.1f}% {solves[c]:7d} "
              f"{ms:12.3f} {mf:11.3f}")

    print(f"\npositivity: top-1 on {100 * top1['positivity'] / n:.1f}% of "
          f"{n} statements, solves {solves['positivity']}")
    zero_top1 = [c for c in CLOSERS if top1[c] == 0]
    print(f"never top-1: {zero_top1} "
          f"(solves: {[solves[c] for c in zero_top1]})")


if __name__ == "__main__":
    main()
