#!/usr/bin/env python3
"""Tier 1 experiment 2b: train/test leakage under PSEB's file split.

Counts test proof states and test theorem statements with a
hash-identical twin in train, using the PSEB canonical hashes and the
same file_split (seed 0) the task builder uses.

Usage (Mac):
    python pseb_leakage.py \
        --trace ../backend/raw/mathlib_massive_all.json \
        --out leakage_pseb.json
Stdlib only. Takes a few minutes (single normalization pass).
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pseb_tasks import prepare
from pseb_splits import file_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="leakage_pseb.json")
    args = ap.parse_args()

    print("loading + normalizing trace ...", flush=True)
    records = json.load(open(args.trace, encoding="utf-8"))
    prep = prepare(records)
    steps = prep["steps"]
    print(f"usable steps: {len(steps)}", flush=True)

    # same split reconstruction as pseb_tasks.build_all
    keys = [s["theorem"] for s in steps]
    thm_file = {}
    for rec in records:
        k = rec.get("theorem_name")
        if k:
            thm_file[k] = rec.get("file_path")
    uniq_thm = [{"theorem_name": t, "file_path": thm_file.get(t)}
                for t in dict.fromkeys(keys)]
    assign = file_split(uniq_thm, seed=args.seed)
    test_thm = {t["theorem_name"] for t in uniq_thm
                if assign[t["theorem_name"]] == "test"}

    train_state_h, train_stmt_h = set(), set()
    test_state_n = 0
    for s in steps:
        if s["theorem"] in test_thm:
            test_state_n += 1
        else:
            train_state_h.add(s["before_hash"])
            train_stmt_h.add(s["statement_hash"])
    # second pass over test steps (train sets now complete)
    leak_state = leak_stmt = 0
    test_stmt_n = 0
    test_stmt_seen = set()
    for s in steps:
        if s["theorem"] not in test_thm:
            continue
        if s["before_hash"] in train_state_h:
            leak_state += 1
        if s["statement_hash"] not in test_stmt_seen:
            test_stmt_seen.add(s["statement_hash"])
            test_stmt_n += 1
            if s["statement_hash"] in train_stmt_h:
                leak_stmt += 1

    res = {
        "seed": args.seed,
        "n_test_steps": test_state_n,
        "n_test_statements": test_stmt_n,
        "leaked_states": leak_state,
        "state_leak_rate": leak_state / max(test_state_n, 1),
        "leaked_statements": leak_stmt,
        "statement_leak_rate": leak_stmt / max(test_stmt_n, 1),
    }
    print(f"test steps: {test_state_n}, with state twin in train: "
          f"{leak_state} ({100.0 * res['state_leak_rate']:.2f}%)",
          flush=True)
    print(f"test statements: {test_stmt_n}, with statement twin in train: "
          f"{leak_stmt} ({100.0 * res['statement_leak_rate']:.2f}%)",
          flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
