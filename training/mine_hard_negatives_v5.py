"""Mine same-goal, different-tactic negatives for the V9-v5 fine-tune.

For each Mathlib step, the observed tactic is the positive and a tactic from a
different family in FAMILY_TACTICS is the negative. Negatives are not checked
by the kernel.

Usage:  python -m training.mine_hard_negatives_v5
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
