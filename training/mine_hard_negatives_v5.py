"""V5: tactic-family debiasing negatives -- a different failure mode from
v2/v3/v4.

Diagnosis (evals/claude_generator_audit.py, N=244 miniF2F, real kernel
verdicts for 8 generic closers per theorem): V9-v4's score for a tactic is
almost independent of whether it actually solves the goal. `positivity` has
the highest mean score of all 8 tactics and wins top-1 45% of the time, yet
never solves a single one of 244 theorems; `omega`/`nlinarith`/`simp` are
each top-1 zero times despite being the ONLY solving tactic on dozens of
theorems. mean(score | solves) vs mean(score | fails) is nearly identical
per tactic -- the model has learned a per-tactic base-rate prior from the
303,227-pair training corpus (where `positivity`/`linarith` are frequent),
not goal-conditioned discrimination.

v2/v3/v4 all mined CROSS-THEOREM negatives (a real step from a different
theorem). None of them touch this bias: a cross-theorem negative changes
the goal, so it can't teach the model "positivity is wrong FOR THIS GOAL
specifically, despite being generically common." This miner instead holds
the goal FIXED and swaps in a same-goal, different-tactic-family negative
from FAMILY_TACTICS -- exactly the confusion the diagnosis found.

No kernel calls needed for mining (matching v2/v3/v4's design): a generic
one-word closer swapped onto an arbitrary real Mathlib goal essentially
never happens to also close it (these tactics are narrow -- positivity only
fires on positivity/nonnegativity goals, aesop needs a matching search,
etc.), so the real gold tactic serves as ground truth and the swapped-in
family tactic is treated as a negative. This is the same class of
approximation v2/v3/v4 already make (a cross-theorem step is "probably
wrong" without kernel-checking every candidate); flagged here for the same
reason.

Usage:  PYTORCH_ENABLE_MPS_FALLBACK=1 python -m training.mine_hard_negatives_v5
Writes: datasets/mathlib/hard_negatives_family_v5.json
"""
import json
import os
import random

import torch
from tqdm import tqdm

from prooffilter.lightweight_dual_encoder import LightweightFilterTransformer, DataEncoder

MASSIVE_FILE = "backend/raw/mathlib_massive_all.json"
MODEL_V9_V4 = "models/massive_neural_filter_v9_v4.pth"
VOCAB_FILE = "models/universal_vocab.json"
OUTPUT_FILE = "datasets/mathlib/hard_negatives_family_v5.json"
# The 8 tactics from evals/kernel_verified_eval.py's PLAUSIBLE pool -- the
# exact set the bias was diagnosed on.
FAMILY_TACTICS = ["nlinarith", "norm_num", "ring_nf", "omega", "linarith",
                   "simp", "positivity", "aesop"]
THRESHOLD = 0.55  # keep only family tactics V9-v4 already scores confidently
                   # (i.e. exactly the over-favored ones: positivity, linarith)
SEED = 42
NEG_PER_POSITIVE = 2
MAX_TRIPLETS = 8000
MAX_THEOREMS = 40000  # subsample the 65k-theorem corpus for mining speed

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def main():
    rng = random.Random(SEED)
    theorems = json.load(open(MASSIVE_FILE))
    rng.shuffle(theorems)
    theorems = theorems[:MAX_THEOREMS]

    with open(VOCAB_FILE) as f:
        vocab = json.load(f)
    encoder = DataEncoder(vocab)
    model = LightweightFilterTransformer(len(vocab)).to(device)
    model.load_state_dict(torch.load(MODEL_V9_V4, map_location=device, weights_only=True))
    model.eval()

    candidates = []
    for thm in theorems:
        for step in thm.get("proof_steps", []):
            state = step.get("state_before", "")
            gold = step.get("tactic", "").strip()
            if not state or not gold or "⊢" not in state:
                continue
            gold_head = gold.split()[0] if gold.split() else ""
            pool = [t for t in FAMILY_TACTICS if t != gold_head]
            negs = rng.sample(pool, min(NEG_PER_POSITIVE, len(pool)))
            for neg in negs:
                candidates.append((state, gold, neg))
    rng.shuffle(candidates)
    print(f"{len(candidates)} candidate (goal, gold, family-tactic) triplets "
          f"from {len(theorems)} theorems")

    hard_pairs = []
    for state, positive, negative in tqdm(candidates):
        if len(hard_pairs) >= MAX_TRIPLETS:
            break
        ids, seg = encoder.encode(state, negative)
        with torch.no_grad():
            score = torch.sigmoid(model(ids.to(device), seg.to(device))).item()
        if score > THRESHOLD:
            hard_pairs.append({
                "context": state,
                "positive": positive,
                "negative": negative,
                "v9_v4_score": score,
                "source": "mathlib_family_confusion_v5",
            })

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    with open(OUTPUT_FILE, "w") as f:
        json.dump(hard_pairs, f, indent=2)
    print(f"Mined {len(hard_pairs)} family-confusion hard pairs into {OUTPUT_FILE}")
    from collections import Counter
    print("Negative-tactic distribution:", Counter(p["negative"] for p in hard_pairs))


if __name__ == "__main__":
    main()
