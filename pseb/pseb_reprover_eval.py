#!/usr/bin/env python3
"""ReProver retriever on PSEB tasks T2, T3, T6, T7 and T8 (GPU-ready).

Generalises pseb_reprover_baseline.py (which scores T1 only). Same model and
readout: kaiyuy/leandojo-lean4-retriever-byt5-small, T5 encoder, masked
mean-pool of the last hidden state, L2 normalisation, cosine similarity.

Differences from the T1 script, for speed:
  * device is picked automatically (cuda > mps > cpu); on CUDA the model runs
    in bfloat16 (fp16 is avoided: T5-family encoders can overflow in fp16);
  * every distinct text in the run is embedded once, sorted by length so
    batches carry little padding, with a large batch size on GPU;
  * the whole run's texts are collected first, then scored.

Task handling (same sampling and metrics as pseb_baselines.py, so numbers
line up with baseline_results.json):
  t2, t3   ranking over candidate tactics   -> mrr, recall@1/5/10
  t6       per-state applicability groups   -> accuracy@1
  t7       renamed-copy retrieval           -> accuracy@1
           --t7-dir DIR scores every DIR/*.jsonl as its own condition (the
           matched-control files written by pseb_t7_suite.py --dump-dir);
           otherwise tasks_dir/t7.jsonl is scored as "released".
  t8       1-NN area prediction over statements, same stratified 80/20 split
           as pseb_t8_baseline.py   -> accuracy

ReProver was trained for premise retrieval, so t2/t3/t6 measure transfer to a
different job and are the least informative; t7 and t8 are the ones to run
first.

Usage:
    python pseb_reprover_eval.py --tasks-dir tasks_full --tasks t7,t8 \
        --t7-dir t7_conditions --out reprover_t7_t8.json
    python pseb_reprover_eval.py --tasks-dir tasks_full --tasks t6 \
        --sample 1000 --out reprover_t6.json

Smoke test (CPU or laptop GPU, a few minutes):
    python pseb_reprover_eval.py --tasks-dir tasks_full --tasks t7 \
        --t7-dir t7_conditions --sample 5 --out smoke.json
"""

import argparse
import glob
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pseb_baselines import (candidates_of, evaluate_ranking, group_t6,
                            load_items, query_text, rank_by_score)
from pseb_t8_baseline import load_t8, stratified_split

MODEL_ID = "kaiyuy/leandojo-lean4-retriever-byt5-small"


def pick_device(torch, requested):
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Encoder:
    def __init__(self, device="auto", dtype="auto", batch=None, max_len=512,
                 model_id=MODEL_ID):
        import torch
        from transformers import AutoTokenizer, T5EncoderModel
        self.torch = torch
        self.device = pick_device(torch, device)
        if dtype == "auto":
            dtype = "bfloat16" if self.device.type == "cuda" else "float32"
        self.dtype = getattr(torch, dtype)
        self.batch = batch or (128 if self.device.type == "cuda" else 16)
        self.max_len = max_len
        print("loading %s on %s (%s, batch %d, max_len %d) ..."
              % (model_id, self.device, dtype, self.batch, max_len), flush=True)
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = T5EncoderModel.from_pretrained(
            model_id, torch_dtype=self.dtype).to(self.device)
        self.model.eval()
        if self.device.type == "cuda":
            torch.set_float32_matmul_precision("high")

    def embed_unique(self, texts):
        """Embed each distinct text once. Returns (matrix, text -> row)."""
        import numpy as np
        torch = self.torch
        uniq = list(dict.fromkeys(texts))
        # ByT5 tokens are bytes, so byte length orders texts by token length.
        order = sorted(range(len(uniq)),
                       key=lambda i: len(uniq[i].encode("utf-8")))
        out = np.zeros((len(uniq), self.model.config.d_model), dtype="float32")
        t0 = time.time()
        total = len(uniq)
        for b, start in enumerate(range(0, total, self.batch)):
            idx = order[start:start + self.batch]
            chunk = [uniq[i] for i in idx]
            enc = self.tok(chunk, padding=True, truncation=True,
                           max_length=self.max_len, return_tensors="pt")
            ids = enc["input_ids"].to(self.device)
            att = enc["attention_mask"].to(self.device)
            with torch.no_grad():
                h = self.model(input_ids=ids,
                               attention_mask=att).last_hidden_state
            h = h.float()
            m = att.unsqueeze(-1).float()
            v = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)
            v = torch.nn.functional.normalize(v, p=2, dim=1)
            out[idx] = v.cpu().numpy()
            if b % 20 == 0:
                done = min(start + self.batch, total)
                rate = done / max(1e-9, time.time() - t0)
                print("  embedded %d/%d texts (%.1f/s)" % (done, total, rate),
                      flush=True)
        return out, {t: i for i, t in enumerate(uniq)}


def score_ranking(task, items, enc, seed=0):
    """Rank every item's candidates with the retriever; return a summary."""
    tie_rng = random.Random("pseb-ties-%d" % seed)
    prepared, texts = [], []
    for it in items:
        q = query_text(task, it)
        cands, positives = candidates_of(task, it)
        prepared.append((q, cands, positives))
        texts.append(q)
        texts.extend(cands)
    emb, index = enc.embed_unique(texts)
    res = {"rr": [], "r1": [], "r5": [], "r10": []}
    for q, cands, positives in prepared:
        qv = emb[index[q]]
        cv = emb[[index[c] for c in cands]]
        order = rank_by_score((cv @ qv).tolist(), tie_rng)
        rr, r_at = evaluate_ranking([cands[i] for i in order], positives)
        res["rr"].append(rr)
        res["r1"].append(r_at[1])
        res["r5"].append(r_at[5])
        res["r10"].append(r_at[10])
    n = len(items)
    if task in ("t6", "t7"):
        return {"n_queries": n, "accuracy@1": sum(res["r1"]) / n}
    return {"n_queries": n, "mrr": sum(res["rr"]) / n,
            "recall@1": sum(res["r1"]) / n, "recall@5": sum(res["r5"]) / n,
            "recall@10": sum(res["r10"]) / n}


def run_t8(tasks_dir, enc, seed, sample):
    import numpy as np
    items = load_t8(os.path.join(tasks_dir, "t8.jsonl"))
    # Split first on the full set, exactly as pseb_t8_baseline.py does, then
    # sample within each side. Sampling before the split would shrink or drop
    # rare areas before stratified_split ever sees them, giving a different,
    # non-comparable split.
    train, test = stratified_split(items, seed=seed)
    if sample and len(train) > sample:
        train = random.Random(seed).sample(train, sample)
    if sample and len(test) > sample:
        test = random.Random(seed).sample(test, sample)
    tr_s, tr_a = [s for s, _ in train], [a for _, a in train]
    te_s, te_a = [s for s, _ in test], [a for _, a in test]
    emb, index = enc.embed_unique(tr_s + te_s)
    trv = emb[[index[s] for s in tr_s]]
    tev = emb[[index[s] for s in te_s]]
    preds = [tr_a[i] for i in (tev @ trv.T).argmax(axis=1).tolist()]
    acc = sum(p == t for p, t in zip(preds, te_a)) / max(1, len(te_a))
    return {"n_train": len(train), "n_test": len(test), "accuracy": acc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks-dir", required=True)
    ap.add_argument("--tasks", default="t7,t8")
    ap.add_argument("--t7-dir", default=None,
                    help="dir of matched-control condition files (*.jsonl)")
    ap.add_argument("--sample", type=int, default=1000,
                    help="queries per task (0 = all); t8 = statements")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto",
                    choices=["auto", "float32", "bfloat16", "float16"])
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--out", default="reprover_eval.json")
    args = ap.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    enc = Encoder(args.device, args.dtype, args.batch, args.max_len)
    out = {"config": {"model": MODEL_ID, "device": str(enc.device),
                      "dtype": str(enc.dtype), "batch": enc.batch,
                      "max_len": args.max_len, "sample": args.sample,
                      "seed": args.seed, "tasks": tasks,
                      "readout": "masked mean-pool + L2 norm, cosine"},
           "results": {}}
    t_all = time.time()
    for task in tasks:
        t0 = time.time()
        print("== %s" % task, flush=True)
        if task == "t8":
            res = {"reprover": run_t8(args.tasks_dir, enc, args.seed,
                                      args.sample)}
        elif task == "t7":
            res = {}
            if args.t7_dir:
                for path in sorted(glob.glob(os.path.join(args.t7_dir,
                                                          "*.jsonl"))):
                    name = os.path.splitext(os.path.basename(path))[0]
                    items = load_items(path, args.sample, args.seed)
                    res[name] = score_ranking("t7", items, enc, args.seed)
                    print("  t7/%s acc@1=%.3f" % (name,
                          res[name]["accuracy@1"]), flush=True)
            else:
                items = load_items(os.path.join(args.tasks_dir, "t7.jsonl"),
                                   args.sample, args.seed)
                res["released"] = score_ranking("t7", items, enc, args.seed)
                print("  t7/released acc@1=%.3f"
                      % res["released"]["accuracy@1"], flush=True)
        elif task in ("t2", "t3", "t6"):
            path = os.path.join(args.tasks_dir, task + ".jsonl")
            if task == "t6":
                items = group_t6(load_items(path, 0, args.seed))
                if args.sample and len(items) > args.sample:
                    items = random.Random(args.seed).sample(items, args.sample)
            else:
                items = load_items(path, args.sample, args.seed)
            res = {"reprover": score_ranking(task, items, enc, args.seed)}
            print("  %s %s" % (task, res["reprover"]), flush=True)
        else:
            sys.exit("unsupported task %r (use t2, t3, t6, t7, t8)" % task)
        res["_elapsed_s"] = round(time.time() - t0, 1)
        out["results"][task] = res
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
    out["_total_elapsed_s"] = round(time.time() - t_all, 1)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("wrote %s (total %.0fs)" % (args.out, time.time() - t_all))


if __name__ == "__main__":
    main()
