#!/usr/bin/env python3
"""Baseline runner for PSEB retrieval-style tasks.

Tasks covered: t1, t2, t3, t4, t5 (query -> rank candidates; metrics
recall@1/5/10 and MRR over positives), t6 (weak binary pairs reshaped to
per-state ranking groups; metric accuracy@1, a lower bound under the
assumed-negative labels) and t7 (anchor -> rank positive+negatives;
metric accuracy@1).

Methods:
  random  -- seeded shuffle (sanity floor), always available
  bm25    -- hand-rolled Okapi BM25, stdlib only (lexical baseline)
  minilm  -- all-MiniLM-L6-v2 via sentence-transformers (skipped with a
             clear note when the package is missing; `pip install
             sentence-transformers` to enable)
  freqprior -- train tactic-frequency prior (t2/t3 only; needs
             --freq-file from pseb_tactic_freq.py): ranks candidates by
             descending train count, a test of how far "guess the most
             common tactics" goes

Sampling: --sample N queries per task (seeded, default 1000); tasks with
fewer items use all of them. Deterministic given --seed.

Usage:
    python3 pseb_baselines.py --tasks-dir tasks_full --out baseline_results.json
    python3 pseb_baselines.py --tasks-dir tasks_full --tasks t1,t7 --sample 200

Writes JSON with per-task, per-method metrics plus config and timings.
"""

import argparse
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter

_TOKEN = re.compile(r"[a-z0-9_]+")


def tokenize(text):
    return _TOKEN.findall(text.lower())


# ---------------------------------------------------------------- BM25

class BM25:
    """Okapi BM25 over a fixed corpus; score(query, doc_index)."""

    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.docs = [tokenize(d) for d in docs]
        self.doc_len = [len(d) for d in self.docs]
        self.avgdl = sum(self.doc_len) / max(1, len(self.docs))
        self.df = Counter()
        for d in self.docs:
            for t in set(d):
                self.df[t] += 1
        self.n = len(self.docs)
        self.tf = [Counter(d) for d in self.docs]

    def idf(self, term):
        # Robertson/Sparck-Jones with +0.5 smoothing, floored at 0
        return max(0.0, math.log((self.n - self.df.get(term, 0) + 0.5)
                                 / (self.df.get(term, 0) + 0.5) + 1.0))

    def score(self, query, idx):
        qterms = tokenize(query)
        dl = self.doc_len[idx]
        tf = self.tf[idx]
        s = 0.0
        for t in qterms:
            f = tf.get(t)
            if not f:
                continue
            denom = f + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            s += self.idf(t) * f * (self.k1 + 1) / denom
        return s


# ---------------------------------------------------------------- MiniLM

def minilm_available():
    try:
        import sentence_transformers  # noqa: F401
        return True
    except ImportError:
        return False


class MiniLM:
    """Embed-once ranker: distinct candidate strings embedded a single time."""

    def __init__(self, model_name="all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)
        self._cache = {}

    def embed(self, texts):
        uniq = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if uniq:
            vecs = self.model.encode(uniq, normalize_embeddings=True,
                                    show_progress_bar=False)
            for t, v in zip(uniq, vecs):
                self._cache[t] = v
        import numpy as np
        return np.array([self._cache[t] for t in texts])

    def scores(self, query, candidates):
        qv = self.embed([query])[0]
        cv = self.embed(candidates)
        return (cv @ qv).tolist()


# ---------------------------------------------------------------- task plumbing

def load_items(path, sample, seed):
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


def query_text(task, item):
    if task in ("t6", "t7"):
        return item["anchor"]
    q = item["query"]
    if task == "t3":
        return q["before"] + " " + q["after"]
    return q


def candidates_of(task, item):
    if task in ("t6", "t7"):
        return [item["positive"]] + item["negatives"], {item["positive"]}
    return item["candidates"], set(item["positives"])


def group_t6(items):
    """Reshape flat T6 (state, tactic, label) items into ranking groups.

    One group per (state, observed tactic): the observed tactic is the
    positive, the assumed-negative tactics for the same state are the
    negatives. Weak-label caveat: a "negative" may be an unobserved but
    applicable tactic (false negative), so accuracy@1 is a lower bound.
    """
    by_state = {}
    for it in items:
        by_state.setdefault(it["state"], []).append(it)
    out = []
    for s, grp in by_state.items():
        pos = list(dict.fromkeys(g["tactic"] for g in grp if g["label"] == 1))
        neg = list(dict.fromkeys(g["tactic"] for g in grp if g["label"] == 0))
        if not pos or not neg:
            continue
        for p in pos:
            out.append({"anchor": s, "positive": p, "negatives": neg})
    return out


def rank_by_score(scores, rng):
    """Best-first candidate indices, with ties broken uniformly at random.

    Task items list positives before distractors (and candidates_of puts the
    T6/T7 positive first), so breaking ties by candidate index would hand
    every tie to a positive. That inflates any scorer with coarse scores:
    a BM25 or frequency score of 0 ties with many distractors.
    """
    keys = [rng.random() for _ in scores]
    return sorted(range(len(scores)), key=lambda i: (-scores[i], keys[i]))


def evaluate_ranking(ranked_candidates, positives):
    """ranked_candidates: best-first list. Returns (rr, recall_at)."""
    pos = set(positives)
    rr = 0.0
    hits = 0
    r_at = {}
    for i, c in enumerate(ranked_candidates, 1):
        if c in pos:
            hits += 1
            if rr == 0.0:
                rr = 1.0 / i
        if i in (1, 5, 10):
            r_at[i] = hits / len(pos)
    # candidate lists shorter than k: recall@k = final recall
    for k in (1, 5, 10):
        r_at.setdefault(k, hits / len(pos))
    return rr, r_at


def run_task(task, items, methods, seed, per_query=False, freq=None):
    rng = random.Random(seed)
    # separate stream so tie-breaking leaves the random baseline unchanged
    tie_rng = random.Random("pseb-ties-%d" % seed)
    # per-task candidate universe for BM25 idf
    all_cands = []
    for it in items:
        cands, _ = candidates_of(task, it)
        all_cands.extend(cands)
    bm25 = BM25(all_cands) if "bm25" in methods else None
    cand_index = {c: i for i, c in enumerate(all_cands)}
    minilm = None
    if "minilm" in methods:
        try:
            minilm = MiniLM()
        except Exception as e:  # e.g. torch/transformers version skew
            print("NOTE: minilm disabled at runtime (%s: %s); continuing "
                  "without it" % (type(e).__name__, str(e)[:120]),
                  file=sys.stderr)
            methods = [m for m in methods if m != "minilm"]

    results = {m: {"rr": [], "r1": [], "r5": [], "r10": []} for m in methods}
    t0 = time.time()
    for it in items:
        q = query_text(task, it)
        cands, positives = candidates_of(task, it)
        for m in methods:
            if m == "random":
                order = list(range(len(cands)))
                rng.shuffle(order)
            elif m == "bm25":
                idxs = [cand_index[c] for c in cands]
                scores = [bm25.score(q, i) for i in idxs]
                order = rank_by_score(scores, tie_rng)
            elif m == "minilm":
                order = rank_by_score(minilm.scores(q, cands), tie_rng)
            elif m == "freqprior":
                # train-frequency prior (t2/t3 only): rank candidates by
                # descending train count; unseen tactics sink to the end
                order = rank_by_score([freq.get(c, 0) for c in cands],
                                      tie_rng)
            ranked = [cands[i] for i in order]
            rr, r_at = evaluate_ranking(ranked, positives)
            results[m]["rr"].append(rr)
            results[m]["r1"].append(r_at[1])
            results[m]["r5"].append(r_at[5])
            results[m]["r10"].append(r_at[10])
    elapsed = time.time() - t0

    summary = {}
    for m in methods:
        r = results[m]
        n = len(items)
        summary[m] = {
            "n_queries": n,
            "mrr": sum(r["rr"]) / n,
            "recall@1": sum(r["r1"]) / n,
            "recall@5": sum(r["r5"]) / n,
            "recall@10": sum(r["r10"]) / n,
        }
        if task in ("t6", "t7"):
            # single positive: accuracy@1 == recall@1; surface it plainly
            summary[m]["accuracy@1"] = summary[m].pop("recall@1")
            del summary[m]["recall@5"], summary[m]["recall@10"], \
                summary[m]["mrr"]
    summary["_elapsed_s"] = round(elapsed, 1)
    if per_query:
        # raw per-query lists for bootstrap CIs (rr/r1/r5/r10 per method)
        summary["_per_query"] = {m: results[m] for m in methods
                                 if m in results}
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks-dir", required=True)
    ap.add_argument("--tasks", default="t1,t2,t3,t4,t5,t6,t7")
    ap.add_argument("--sample", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--methods", default="random,bm25,minilm")
    ap.add_argument("--out", default="baseline_results.json")
    ap.add_argument("--per-query", action="store_true",
                    help="include per-query score lists (_per_query) for "
                         "bootstrap confidence intervals")
    ap.add_argument("--freq-file", default=None,
                    help="tactic frequency JSON from pseb_tactic_freq.py; "
                         "enables the 'freqprior' method (t2/t3 only)")
    args = ap.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    freq = None
    if "freqprior" in methods:
        if not args.freq_file:
            print("freqprior needs --freq-file; dropping it",
                  file=sys.stderr)
            methods = [m for m in methods if m != "freqprior"]
        else:
            freq = json.load(open(args.freq_file, encoding="utf-8"))["freq"]
    if "minilm" in methods and not minilm_available():
        print("NOTE: sentence-transformers not installed; skipping minilm "
              "(pip install sentence-transformers to enable)",
              file=sys.stderr)
        methods = [m for m in methods if m != "minilm"]
    if not methods:
        print("no methods left to run", file=sys.stderr)
        sys.exit(1)

    out = {"config": {"tasks": tasks, "methods": methods,
                      "sample": args.sample, "seed": args.seed,
                      "freq_file": args.freq_file},
           "results": {}}
    for task in tasks:
        task_methods = list(methods)
        if "freqprior" in task_methods and task not in ("t2", "t3"):
            print("task %s: freqprior only applies to t2/t3; skipping it"
                  % task, file=sys.stderr)
            task_methods = [m for m in task_methods if m != "freqprior"]
        path = os.path.join(args.tasks_dir, task + ".jsonl")
        # T6: group flat pairs into per-state ranking groups first, then
        # sample groups (sampling flat items would give ragged groups).
        items = load_items(path, args.sample if task != "t6" else 0,
                           args.seed)
        if task == "t6":
            items = group_t6(items)
            if args.sample and len(items) > args.sample:
                items = random.Random(args.seed).sample(items, args.sample)
        print("task %s: %d queries, methods %s" % (task, len(items), task_methods),
              flush=True)
        out["results"][task] = run_task(task, items, task_methods, args.seed,
                                        per_query=args.per_query, freq=freq)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("wrote %s" % args.out)
    for task in tasks:
        # Iterate the methods actually present: a method can be disabled
        # at runtime (e.g. minilm with an incompatible torch) after the
        # methods list was fixed, leaving no entry in results. Skip the
        # "_elapsed_s" bookkeeping entry, which is a float, not a dict.
        for m in out["results"][task]:
            if m.startswith("_"):
                continue
            r = out["results"][task][m]
            keys = [k for k in ("mrr", "recall@1", "recall@5", "recall@10",
                                "accuracy@1") if k in r]
            print("  %s/%s  " % (task, m)
                  + "  ".join("%s=%.3f" % (k, r[k]) for k in keys))


if __name__ == "__main__":
    main()
