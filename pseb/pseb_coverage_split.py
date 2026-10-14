#!/usr/bin/env python3
"""Statement-coverage split for the ReProver T1 comparison (PSEB).

Question: in the tracestmt candidate representation used by
pseb_reprover_baseline.py, is the 26.2% statement coverage applied
roughly equally to positives and distractors? This script replicates
the runner's exact sampling (seed/sample) and lookup
(theorem_name -> statement, first-seen wins) and reports coverage
for positives vs distractors separately -- the check RESULTS.md
item 1 requires before the paper makes a model-level claim.

Stdlib only, pure ASCII. Output: --out JSON + human summary on stdout.

Usage (Mac, needs tasks_full and the raw trace):
    python pseb_coverage_split.py --tasks-dir tasks_full \
        --trace ../backend/raw/mathlib_massive_all.json \
        --out coverage_split.json
"""

import argparse
import json
import os
import random


def load_t1(path, sample, seed):
    # same sampling as pseb_reprover_baseline.py / pseb_baselines.py
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    rng = random.Random(seed)
    if sample and len(items) > sample:
        items = rng.sample(items, sample)
    return items


def build_stmt_map(trace_path):
    # same lookup as pseb_reprover_baseline.py: first-seen wins
    recs = json.load(open(trace_path, encoding="utf-8"))
    m = {}
    for r in recs:
        name = r.get("theorem_name")
        stmt = r.get("statement")
        if name and stmt and name not in m:
            m[name] = stmt
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks-dir", required=True)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--sample", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="coverage_split.json")
    args = ap.parse_args()

    stmt_map = build_stmt_map(args.trace)
    print("statement map: %d theorems" % len(stmt_map), flush=True)
    items = load_t1(os.path.join(args.tasks_dir, "t1.jsonl"),
                    args.sample, args.seed)
    print("t1: %d queries" % len(items), flush=True)

    cov = lambda ident: ident in stmt_map

    # distinct-level
    pos_distinct = set()
    dis_distinct = set()
    # occurrence-weighted
    pos_covered = pos_total = 0
    dis_covered = dis_total = 0
    all_covered = all_total = 0
    # per-query
    q_allpos = 0
    q_nopos = 0
    q_allcand = 0

    for it in items:
        positives = set(it["positives"])
        cands = it["candidates"]
        pos_distinct |= positives
        dis_distinct |= set(cands) - positives
        p_cov_all = True
        p_cov_none = True
        c_cov_all = True
        for c in cands:
            hit = cov(c)
            all_total += 1
            if hit:
                all_covered += 1
            if c in positives:
                pos_total += 1
                if hit:
                    pos_covered += 1
                p_cov_all = p_cov_all and hit
                p_cov_none = p_cov_none and (not hit)
            else:
                dis_total += 1
                if hit:
                    dis_covered += 1
            c_cov_all = c_cov_all and hit
        if p_cov_all:
            q_allpos += 1
        if p_cov_none:
            q_nopos += 1
        if c_cov_all:
            q_allcand += 1

    def frac(num, den):
        return num / den if den else 0.0

    results = {
        "n_queries": len(items),
        "distinct_candidates": len(pos_distinct | dis_distinct),
        "distinct_covered": sum(1 for c in (pos_distinct | dis_distinct)
                                if cov(c)),
        "distinct_positives": len(pos_distinct),
        "distinct_positives_covered":
            sum(1 for c in pos_distinct if cov(c)),
        "distinct_distractors": len(dis_distinct),
        "distinct_distractors_covered":
            sum(1 for c in dis_distinct if cov(c)),
        "occ_positives_total": pos_total,
        "occ_positives_covered": pos_covered,
        "occ_positives_coverage": frac(pos_covered, pos_total),
        "occ_distractors_total": dis_total,
        "occ_distractors_covered": dis_covered,
        "occ_distractors_coverage": frac(dis_covered, dis_total),
        "occ_all_coverage": frac(all_covered, all_total),
        "queries_all_positives_covered": q_allpos,
        "queries_no_positive_covered": q_nopos,
        "queries_all_candidates_covered": q_allcand,
    }
    results["distinct_all_coverage"] = (
        results["distinct_covered"] / results["distinct_candidates"]
        if results["distinct_candidates"] else 0.0)
    results["distinct_positives_coverage"] = (
        results["distinct_positives_covered"] / results["distinct_positives"]
        if results["distinct_positives"] else 0.0)
    results["distinct_distractors_coverage"] = (
        results["distinct_distractors_covered"] /
        results["distinct_distractors"]
        if results["distinct_distractors"] else 0.0)

    out = {"config": {"sample": args.sample, "seed": args.seed,
                      "tasks_dir": args.tasks_dir,
                      "trace": args.trace},
           "results": results}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("distinct coverage: all %.3f (%d/%d), positives %.3f (%d/%d), "
          "distractors %.3f (%d/%d)" % (
              results["distinct_all_coverage"],
              results["distinct_covered"], results["distinct_candidates"],
              results["distinct_positives_coverage"],
              results["distinct_positives_covered"],
              results["distinct_positives"],
              results["distinct_distractors_coverage"],
              results["distinct_distractors_covered"],
              results["distinct_distractors"]), flush=True)
    print("occurrence-weighted coverage: positives %.3f, distractors %.3f" %
          (results["occ_positives_coverage"],
           results["occ_distractors_coverage"]), flush=True)
    print("queries: all-positives-covered %d/%d, no-positive-covered %d/%d" %
          (q_allpos, len(items), q_nopos, len(items)), flush=True)
    print("wrote %s" % args.out, flush=True)


if __name__ == "__main__":
    main()
