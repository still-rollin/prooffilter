#!/usr/bin/env python3
"""T7 invariance suite: separates real invariance failure from construction bias.

Why this exists. In the original T7 (pseb_tasks.build_t7) the positive has
every hypothesis renamed to v0, v1, ... while the negatives are mined by
rare-token overlap with the anchor and keep their original names. The right
answer is therefore the *least* lexically similar candidate by construction,
so any lexical method scores below chance regardless of what it understands.

This script rebuilds T7 from the raw trace under several conditions and runs
the same baselines on each:

  noop           positive = anchor, unchanged        (ceiling / sanity)
  legacy         positive renamed, negatives raw     (reproduces original T7)
  neutral_canon  positive AND negatives renamed v0.. (names carry no signal)
  neutral_fresh  positive AND negatives renamed with independent random
                 identifiers (no shared naming scheme to exploit)

Reading the result: legacy minus neutral_* is the part of the original
"below chance" that is a construction artifact. What remains under neutral_*
is genuine sensitivity to renaming.

Usage:
    python3 pseb_t7_suite.py --trace ../backend/raw/mathlib_massive_all.json \
        --n 1000 --seed 0 --methods random,bm25,minilm --out t7_suite.json
"""

import argparse
import json
import os
import random
import string
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from pseb_normalize import (ascii_view, serialize_state, _hyp_names, _IDENT,
                            normalize_theorem)
from pseb_splits import file_split
import pseb_tasks as T
import pseb_baselines as B


def rename(raw, style, rng):
    """Rename hypotheses declared in `raw` (multi-line state); return ASCII view."""
    s = serialize_state(raw)
    names = set(_hyp_names(raw))
    if not names:
        return ascii_view(s)
    ordered = []
    for tok in _IDENT.finditer(s):
        t = tok.group(0)
        if t in names and t not in ordered:
            ordered.append(t)
    if style == "canon":
        mapping = {n: "v%d" % i for i, n in enumerate(ordered)}
    else:  # fresh: independent random identifiers, never colliding with names
        used = set(_IDENT.findall(s))
        mapping = {}
        for n in ordered:
            while True:
                cand = "".join(rng.choice(string.ascii_lowercase)
                               for _ in range(rng.randint(3, 5)))
                if cand not in used:
                    used.add(cand)
                    mapping[n] = cand
                    break
    return ascii_view(_IDENT.sub(lambda m: mapping.get(m.group(0), m.group(0)), s))


def load(trace_path):
    records = json.load(open(trace_path, encoding="utf-8"))
    steps, raws = [], []
    for rec in records:
        norm = normalize_theorem(rec)
        if not norm["ok"]:
            continue
        raw_steps = rec.get("proof_steps", [])
        key = rec.get("theorem_name")
        for j, st in enumerate(norm["steps"]):
            if not st["state_before"] or not st["tactic"] or not st["state_before_hash"]:
                continue
            raw = raw_steps[j]["state_before"] if j < len(raw_steps) else None
            if not raw:
                continue
            steps.append({"theorem": key, "file_path": rec.get("file_path"),
                          "ascii": st["state_before_ascii"],
                          "hash": st["state_before_hash"]})
            raws.append(raw)
    return records, steps, raws


def build_conditions(steps, raws, test_idx, n, seed):
    rng = random.Random(seed)
    pool_states = [steps[i]["ascii"] for i in test_idx]
    pool_hashes = [steps[i]["hash"] for i in test_idx]
    index, df = T._token_overlap_index(pool_states)
    pos_of = {g: p for p, g in enumerate(test_idx)}
    hash_group = {}
    for i, s in enumerate(steps):
        hash_group.setdefault(s["hash"], set()).add(i)

    cands = [i for i in test_idx
             if rename(raws[i], "canon", rng) != steps[i]["ascii"]]
    sample = rng.sample(cands, min(n, len(cands)))

    conds = {k: [] for k in ("noop", "legacy", "neutral_canon", "neutral_fresh")}
    for i in sample:
        anchor = steps[i]["ascii"]
        hard = T._hard_negatives(anchor, steps[i]["hash"], index, df,
                                 pool_hashes, 5, pos_of[i])
        neg_idx = [test_idx[j] for j in hard]
        banned = hash_group[steps[i]["hash"]] | set(neg_idx)
        while len(neg_idx) < 9:
            j = rng.randrange(len(steps))
            if j not in banned:
                banned.add(j)
                neg_idx.append(j)
        raw_negs = [raws[j] for j in neg_idx]
        asc_negs = [steps[j]["ascii"] for j in neg_idx]
        conds["noop"].append({"anchor": anchor, "positive": anchor,
                              "negatives": asc_negs})
        conds["legacy"].append({"anchor": anchor,
                                "positive": rename(raws[i], "canon", rng),
                                "negatives": asc_negs})
        conds["neutral_canon"].append({
            "anchor": anchor, "positive": rename(raws[i], "canon", rng),
            "negatives": [rename(r, "canon", rng) for r in raw_negs]})
        conds["neutral_fresh"].append({
            "anchor": anchor, "positive": rename(raws[i], "fresh", rng),
            "negatives": [rename(r, "fresh", rng) for r in raw_negs]})
    return conds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--methods", default="random,bm25,minilm")
    ap.add_argument("--out", default="t7_suite.json")
    ap.add_argument("--dump-dir", default=None,
                    help="write each condition as <name>.jsonl (anchor, "
                         "positive, negatives) so other scripts can score "
                         "it without the raw trace")
    ap.add_argument("--dump-only", action="store_true",
                    help="build and dump the conditions, skip baselines")
    a = ap.parse_args()

    methods = [m for m in a.methods.split(",") if m]
    if "minilm" in methods and not B.minilm_available():
        print("NOTE: sentence-transformers missing; skipping minilm", file=sys.stderr)
        methods.remove("minilm")

    records, steps, raws = load(a.trace)
    thm_file = {}
    for st in steps:
        thm_file.setdefault(st["theorem"], st["file_path"])
    uniq = [{"theorem_name": t, "file_path": f} for t, f in thm_file.items()]
    assign = file_split(uniq, seed=0)  # same split as the released tasks
    test_thm = {t["theorem_name"] for t in uniq if assign[t["theorem_name"]] == "test"}
    test_idx = [i for i, s in enumerate(steps) if s["theorem"] in test_thm]
    print("steps %d, test steps %d" % (len(steps), len(test_idx)), flush=True)

    conds = build_conditions(steps, raws, test_idx, a.n, a.seed)
    if a.dump_dir:
        os.makedirs(a.dump_dir, exist_ok=True)
        for name, items in conds.items():
            with open(os.path.join(a.dump_dir, name + ".jsonl"), "w",
                      encoding="utf-8") as f:
                for it in items:
                    f.write(json.dumps({"task": "t7", "condition": name, **it},
                                       ensure_ascii=False) + "\n")
        print("dumped %d conditions to %s" % (len(conds), a.dump_dir), flush=True)
    if a.dump_only:
        return
    out = {"config": {"n": a.n, "seed": a.seed, "methods": methods}, "results": {}}
    for name, items in conds.items():
        res = B.run_task("t7", items, methods, a.seed)
        out["results"][name] = res
        print("%-14s n=%d  " % (name, len(items)) + "  ".join(
            "%s=%.3f" % (m, res[m]["accuracy@1"]) for m in methods), flush=True)
    json.dump(out, open(a.out, "w"), indent=2)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
