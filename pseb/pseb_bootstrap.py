#!/usr/bin/env python3
"""Pooled means and percentile bootstrap CIs from per-query baseline results.

Pools the per-query scores (written by pseb_baselines.py --per-query) of
several result files, e.g. seeds 1 and 2 (n = 2 x 1000), and reports a 95%
percentile bootstrap interval per (task, method). These are the intervals
behind the paper's BM25-vs-MiniLM comparisons in Sec. 5.3.

Metric per task: MRR (per-query reciprocal rank) for ranking tasks, and
accuracy@1 (per-query recall@1, single positive) for t6/t7.

Usage:
    python3 pseb_bootstrap.py results/baseline_seed1.json results/baseline_seed2.json \
        --out results/bootstrap_seed12.json

Stdlib only. Deterministic given --seed.
"""

import argparse
import json
import random

SINGLE_POSITIVE = ("t6", "t7")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--resamples", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    pooled = {}  # (task, method) -> list of per-query scores
    for path in args.files:
        res = json.load(open(path, encoding="utf-8"))["results"]
        for task, r in res.items():
            pq = r.get("_per_query")
            if not pq:
                raise SystemExit("%s/%s has no _per_query; rerun with --per-query" % (path, task))
            key = "r1" if task in SINGLE_POSITIVE else "rr"
            for method, lists in pq.items():
                pooled.setdefault((task, method), []).extend(lists[key])

    rng = random.Random(args.seed)
    out = {"config": {"files": args.files, "resamples": args.resamples,
                      "seed": args.seed, "interval": "95% percentile"},
           "results": {}}
    for (task, method), xs in sorted(pooled.items()):
        n = len(xs)
        means = sorted(sum(rng.choices(xs, k=n)) / n for _ in range(args.resamples))
        lo = means[int(0.025 * args.resamples)]
        hi = means[int(0.975 * args.resamples) - 1]
        metric = "accuracy@1" if task in SINGLE_POSITIVE else "mrr"
        out["results"].setdefault(task, {})[method] = {
            "n": n, metric: sum(xs) / n, "ci95": [lo, hi]}
        print("%s/%-7s %s=%.3f  [%.3f, %.3f]  n=%d"
              % (task, method, metric, sum(xs) / n, lo, hi, n))

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
