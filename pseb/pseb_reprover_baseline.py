#!/usr/bin/env python3
"""ReProver retriever baseline on PSEB T1 (domain-trained premise retriever).

Model: kaiyuy/leandojo-lean4-retriever-byt5-small (T5EncoderModel,
d_model=1472, MIT licence). Readout: masked mean-pool of the encoder's
last hidden state + L2 normalisation, cosine similarity. This is the
standard DPR-style readout for T5-encoder retrievers; LeanDojo trains
this checkpoint with in-batch negatives on (state, premise) pairs from
a LeanDojo Mathlib trace.

Candidate text variants (--candidate-text):
  ident      - the dotted identifier string as-is (weak control: tests
               whether the retriever's Lean-trained state encoder alone
               beats MiniLM, with no declaration text)
  tracestmt  - the trace theorem statement when the identifier matches a
               theorem_name in --trace, else the identifier string.
               Coverage is reported; this is the closer analogue of
               ReProver's declaration-text corpus.

Metrics: mrr, recall@1/5/10 over the same sampled T1 items as the main
baseline runner (same --sample/--seed defaults), so numbers are directly
comparable with baseline_results.json.

Usage (needs torch>=2.4 and transformers):
    python pseb_reprover_baseline.py --tasks-dir tasks_full \
        --trace ../backend/raw/mathlib_massive_all.json \
        --candidate-text tracestmt --out reprover_t1.json
"""

import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pseb_baselines import evaluate_ranking, rank_by_score

MODEL_ID = "kaiyuy/leandojo-lean4-retriever-byt5-small"
MAX_LEN = 512
BATCH = 16


class ReProverRetriever:
    def __init__(self, model_id=MODEL_ID):
        import torch
        from transformers import AutoTokenizer, T5EncoderModel
        self.torch = torch
        self.device = torch.device(
            "mps" if torch.backends.mps.is_available() else "cpu")
        print("loading %s on %s ..." % (model_id, self.device), flush=True)
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = T5EncoderModel.from_pretrained(model_id).to(self.device)
        self.model.eval()
        self._cache = {}

    def embed(self, texts):
        torch = self.torch
        uniq = [t for t in dict.fromkeys(texts) if t not in self._cache]
        for i in range(0, len(uniq), BATCH):
            chunk = uniq[i:i + BATCH]
            enc = self.tok(chunk, padding=True, truncation=True,
                           max_length=MAX_LEN, return_tensors="pt")
            input_ids = enc["input_ids"].to(self.device)
            mask = enc["attention_mask"].to(self.device).unsqueeze(-1)
            with torch.no_grad():
                h = self.model(input_ids=input_ids,
                               attention_mask=enc["attention_mask"].to(
                                   self.device)).last_hidden_state
            # masked mean-pool + L2 norm
            summed = (h * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1e-9)
            vecs = (summed / counts)
            vecs = torch.nn.functional.normalize(vecs, p=2, dim=1)
            for t, v in zip(chunk, vecs):
                self._cache[t] = v.cpu()
        import numpy as np
        return np.stack([self._cache[t].numpy() for t in texts])


def load_t1(path, sample, seed):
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
    """theorem_name -> statement from the raw trace (for tracestmt mode)."""
    print("loading trace for statement lookup ...", flush=True)
    recs = json.load(open(trace_path, encoding="utf-8"))
    m = {}
    for r in recs:
        name = r.get("theorem_name")
        stmt = r.get("statement")
        if name and stmt and name not in m:
            m[name] = stmt
    print("statement map: %d theorems" % len(m), flush=True)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks-dir", required=True)
    ap.add_argument("--trace", default=None,
                    help="raw trace JSON for tracestmt candidate text")
    ap.add_argument("--candidate-text", default="tracestmt",
                    choices=["ident", "tracestmt"])
    ap.add_argument("--sample", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="reprover_t1.json")
    args = ap.parse_args()

    stmt_map = {}
    if args.candidate_text == "tracestmt":
        if not args.trace:
            sys.exit("--candidate-text tracestmt needs --trace")
        stmt_map = build_stmt_map(args.trace)

    items = load_t1(os.path.join(args.tasks_dir, "t1.jsonl"),
                    args.sample, args.seed)
    print("t1: %d queries" % len(items), flush=True)

    def cand_text(ident):
        if args.candidate_text == "tracestmt":
            return stmt_map.get(ident, ident)
        return ident

    # coverage report for tracestmt mode
    if stmt_map:
        all_cands = {c for it in items for c in it["candidates"]}
        hit = sum(1 for c in all_cands if c in stmt_map)
        print("candidate statement coverage: %d/%d (%.1f%%)"
              % (hit, len(all_cands), 100.0 * hit / len(all_cands)),
              flush=True)

    retr = ReProverRetriever()

    results = {"rr": [], "r1": [], "r5": [], "r10": []}
    tie_rng = random.Random("pseb-ties-%d" % args.seed)
    t0 = time.time()
    for it in items:
        q = it["query"]
        cands = it["candidates"]
        positives = set(it["positives"])
        texts = [cand_text(c) for c in cands]
        qv = retr.embed([q])[0]
        cv = retr.embed(texts)
        sims = cv @ qv
        order = rank_by_score(sims.tolist(), tie_rng)
        ranked = [cands[i] for i in order]
        rr, r_at = evaluate_ranking(ranked, positives)
        results["rr"].append(rr)
        results["r1"].append(r_at[1])
        results["r5"].append(r_at[5])
        results["r10"].append(r_at[10])

    n = len(items)
    summary = {
        "n_queries": n,
        "mrr": sum(results["rr"]) / n,
        "recall@1": sum(results["r1"]) / n,
        "recall@5": sum(results["r5"]) / n,
        "recall@10": sum(results["r10"]) / n,
        "candidate_text": args.candidate_text,
        "_elapsed_s": round(time.time() - t0, 1),
    }
    out = {"config": {"model": MODEL_ID, "candidate_text": args.candidate_text,
                      "sample": args.sample, "seed": args.seed,
                      "readout": "masked mean-pool + L2 norm, cosine",
                      "max_len": MAX_LEN},
           "results": {"t1": {"reprover": summary}}}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("wrote %s" % args.out)
    print("  t1/reprover  mrr=%.3f  recall@1=%.3f  recall@5=%.3f  "
          "recall@10=%.3f" % (summary["mrr"], summary["recall@1"],
                              summary["recall@5"], summary["recall@10"]))


if __name__ == "__main__":
    main()
