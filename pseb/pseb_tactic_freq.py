#!/usr/bin/env python3
"""Tactic frequency table from the TRAIN split (frequency-prior baseline).

Counts normalized tactic strings over train-theorem steps, using the same
file_split (seed 0) the benchmark uses. The baseline runner's `freqprior`
method ranks T2/T3 candidates by these counts: "always guess the most
common tactics". Stdlib only; deterministic.

Usage (Mac):
    python pseb_tactic_freq.py \
        --trace ../backend/raw/mathlib_massive_all.json \
        --out tactic_freq.json
Takes a few minutes (single normalization pass).
"""

import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pseb_tasks import prepare
from pseb_splits import file_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="tactic_freq.json")
    args = ap.parse_args()

    print("loading + normalizing trace ...", flush=True)
    records = json.load(open(args.trace, encoding="utf-8"))
    prep = prepare(records)
    steps = prep["steps"]
    print("usable steps: %d" % len(steps), flush=True)

    # same split reconstruction as pseb_tasks.build_all / pseb_leakage
    keys = [s["theorem"] for s in steps]
    thm_file = {}
    for rec in records:
        k = rec.get("theorem_name")
        if k:
            thm_file[k] = rec.get("file_path")
    uniq_thm = [{"theorem_name": t, "file_path": thm_file.get(t)}
                for t in dict.fromkeys(keys)]
    assign = file_split(uniq_thm, seed=args.seed)
    train_thm = {t["theorem_name"] for t in uniq_thm
                 if assign[t["theorem_name"]] == "train"}

    freq = Counter()
    n_train = 0
    for s in steps:
        if s["theorem"] in train_thm:
            n_train += 1
            freq[s["tactic"]] += 1

    # most-common-first ordering kept for readability; the runner only
    # needs the mapping
    res = {"seed": args.seed,
           "n_train_steps": n_train,
           "n_distinct_tactics": len(freq),
           "freq": dict(freq.most_common())}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    top5 = freq.most_common(5)
    print("train steps: %d, distinct tactics: %d" % (n_train, len(freq)))
    print("top 5: %s" % ", ".join("%s (%d)" % (t[:40], c) for t, c in top5))
    print("wrote %s" % args.out)


if __name__ == "__main__":
    main()
