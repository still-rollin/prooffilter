#!/usr/bin/env python3
"""T8 clustering baseline: k-NN area prediction over theorem statements.

T8 items are (statement, area) with no candidate lists, so the retrieval
runner cannot score them. This script measures whether statement text
alone predicts the subject-division area: a seeded stratified 80/20
split, then nearest-neighbour area prediction on the test split.

Methods:
  random     -- area sampled from the train distribution (sanity floor)
  knn-bm25   -- BM25 over train statements, area of top-1 neighbour
  knn-minilm -- all-MiniLM-L6-v2 cosine, area of top-1 neighbour

Metric: accuracy on the test split. Deterministic given --seed.

Usage:
    python3 pseb_t8_baseline.py --tasks-dir tasks_full --out t8_baseline.json
"""

import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pseb_baselines import BM25, MiniLM, minilm_available


def load_t8(path):
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                d = json.loads(line)
                items.append((d["statement"], d["area"]))
    return items


def stratified_split(items, seed=0, train_frac=0.8):
    rng = random.Random(seed)
    by_area = {}
    for s, a in items:
        by_area.setdefault(a, []).append((s, a))
    train, test = [], []
    for a, grp in by_area.items():
        rng.shuffle(grp)
        n_train = max(1, int(len(grp) * train_frac))
        train.extend(grp[:n_train])
        test.extend(grp[n_train:])
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks-dir", required=True)
    ap.add_argument("--methods", default="random,knn-bm25,knn-minilm")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="t8_baseline.json")
    args = ap.parse_args()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    if "knn-minilm" in methods and not minilm_available():
        print("NOTE: sentence-transformers not installed; skipping knn-minilm",
              file=sys.stderr)
        methods = [m for m in methods if m != "knn-minilm"]
    if not methods:
        print("no methods left to run", file=sys.stderr)
        sys.exit(1)

    items = load_t8(os.path.join(args.tasks_dir, "t8.jsonl"))
    train, test = stratified_split(items, seed=args.seed)
    print("t8: %d train / %d test statements, %d areas"
          % (len(train), len(test),
             len({a for _, a in items})), flush=True)
    train_stmts = [s for s, _ in train]
    train_areas = [a for _, a in train]
    test_stmts = [s for s, _ in test]
    test_areas = [a for _, a in test]

    # method setup
    bm25 = BM25(train_stmts) if "knn-bm25" in methods else None
    minilm = None
    if "knn-minilm" in methods:
        try:
            minilm = MiniLM()
        except Exception as e:
            print("NOTE: knn-minilm disabled at runtime (%s: %s); continuing "
                  "without it" % (type(e).__name__, str(e)[:120]),
                  file=sys.stderr)
            methods = [m for m in methods if m != "knn-minilm"]
    if minilm is not None:
        import numpy as np
        train_vecs = minilm.embed(train_stmts)

    rng = random.Random(args.seed)
    from collections import Counter
    area_dist = Counter(train_areas)
    areas, weights = zip(*area_dist.items())

    out = {"config": {"methods": methods, "seed": args.seed,
                      "n_train": len(train), "n_test": len(test)},
           "results": {}}
    t0 = time.time()
    for m in methods:
        correct = 0
        if m == "knn-minilm":
            test_vecs = minilm.embed(test_stmts)
            sims = test_vecs @ train_vecs.T
            preds = [train_areas[i] for i in sims.argmax(axis=1).tolist()]
            correct = sum(p == t for p, t in zip(preds, test_areas))
        else:
            for q, gold in zip(test_stmts, test_areas):
                if m == "random":
                    pred = rng.choices(areas, weights=weights, k=1)[0]
                elif m == "knn-bm25":
                    scores = [bm25.score(q, i) for i in range(len(train_stmts))]
                    pred = train_areas[max(range(len(scores)),
                                           key=lambda i: scores[i])]
                else:
                    raise ValueError(m)
                correct += (pred == gold)
        acc = correct / max(1, len(test))
        out["results"][m] = {"n_test": len(test), "accuracy": acc}
        print("  t8/%s  accuracy=%.3f" % (m, acc), flush=True)
    out["_elapsed_s"] = round(time.time() - t0, 1)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("wrote %s" % args.out)


if __name__ == "__main__":
    main()
