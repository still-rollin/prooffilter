"""Fraction of tactic tokens that map to <UNK> under the scorer's whitespace
tokenisation (prooffilter.lightweight_dual_encoder.DataEncoder).

Reports the rate on (a) the Mathlib training steps and (b) the replay-audit
steps (DeepSeek proof steps).  Writes logs/unk_rate.json.

Usage: python -m evals.measure_unk_rate
"""
import json

vocab = json.load(open("models/universal_vocab.json"))


def rate(tactics):
    n = u = 0
    for t in tactics:
        for tok in t.split():
            n += 1
            u += tok not in vocab
    return u / max(n, 1), n


train = [s["tactic"] for th in json.load(open("backend/raw/mathlib_massive_all.json"))
         for s in th["proof_steps"]]
replay = [s for th in json.load(open("data/minif2f_deepseek_proofs.json"))
          for s in (th.get("steps") or th["proof"].split("\n"))]
(r_tr, n_tr), (r_rp, n_rp) = rate(train), rate(replay)
res = {"train_unk_rate": r_tr, "train_tactic_tokens": n_tr,
       "replay_unk_rate": r_rp, "replay_tactic_tokens": n_rp}
print(json.dumps(res, indent=2))
json.dump(res, open("logs/unk_rate.json", "w"), indent=2)
