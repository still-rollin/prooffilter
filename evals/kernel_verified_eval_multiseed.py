"""Kernel-verified selection over 5 seeds (paper Table III, solve rate).

Re-runs evals.kernel_verified_eval with seeds 42-46 and reports mean and
standard deviation per configuration. Verdicts come from
logs/kernel_eval_state.json; uncached candidates are sent to the kernel.

Usage:  python -m evals.kernel_verified_eval_multiseed
"""
import random
import statistics

import pandas as pd

from evals.kernel_verified_eval import (
    CSV_FILE, VOCAB_FILE, MODELS, BEAM_W, Scorer, make_candidates, select,
    load_state, save_state, run_batch, BATCH_SIZE,
)

SEEDS = [42, 43, 44, 45, 46]
# ccp_v9_v4 is the refined-scorer row (V9-v4 + CCP); it is included in the
# default set alongside the configurations reported in the paper.
CONFIGS = ["baseline", "symbolic_only", "ccp_v5", "ccp_v9", "ccp_v9_v4"]


def main():
    import json
    with open(VOCAB_FILE) as f:
        vocab = json.load(f)
    scorers = {v: Scorer(p, vocab) for v, p in MODELS.items()}
    df = pd.read_csv(CSV_FILE)
    statements = [str(s).strip() for s in df["Full_Statement"]]

    state = load_state()
    verdicts = state["verdicts"]
    valid_idx = [i for i in range(len(statements)) if verdicts.get(f"VAL{i}", False)]
    print(f"Valid statements: {len(valid_idx)}/{len(statements)} | seeds={SEEDS}")

    per_seed_selections = {}
    for seed in SEEDS:
        cand_sets = {i: make_candidates(random.Random(seed * 1000 + i)) for i in valid_idx}
        per_seed_selections[seed] = {
            mode: {i: select(statements[i], cand_sets[i], mode, scorers) for i in valid_idx}
            for mode in CONFIGS
        }

    todo = []
    seen = set()
    for seed in SEEDS:
        for mode in CONFIGS:
            for i in valid_idx:
                for tac in per_seed_selections[seed][mode][i]:
                    key = f"{i}|||{tac}"
                    if key not in verdicts and key not in seen:
                        seen.add(key)
                        todo.append((key, statements[i], tac))
    print(f"[kernel] {len(todo)} unique attempts not already cached")
    for b in range(0, len(todo), BATCH_SIZE):
        chunk = todo[b:b + BATCH_SIZE]
        print(f"[kernel] batch {b // BATCH_SIZE + 1}/{-(-len(todo) // BATCH_SIZE)}")
        verdicts.update(run_batch(chunk))
        save_state(state)

    print("\n" + "=" * 78)
    print(f"MULTI-SEED KERNEL-VERIFIED RESULTS (N={len(valid_idx)}, W={BEAM_W}, seeds={SEEDS})")
    print("=" * 78)
    print(f"{'config':<14} | solve rate (mean +/- std)  | kernel calls/thm")
    for mode in CONFIGS:
        rates, calls = [], []
        for seed in SEEDS:
            sel = per_seed_selections[seed][mode]
            solved = sum(1 for i in valid_idx if any(verdicts.get(f"{i}|||{t}", False) for t in sel[i]))
            rates.append(100 * solved / len(valid_idx))
            calls.append(sum(len(sel[i]) for i in valid_idx) / len(valid_idx))
        r_mean, r_std = statistics.mean(rates), statistics.stdev(rates)
        c_mean = statistics.mean(calls)
        print(f"{mode:<14} | {r_mean:5.1f}% +/- {r_std:4.1f}          | {c_mean:5.2f}   (raw: {[round(r,1) for r in rates]})")


if __name__ == "__main__":
    main()
