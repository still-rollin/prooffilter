"""V4: larger-volume domain-matched hard-negative mining, scored against
V9-v2 (not V5) so the "hard" filter targets what the model we are about to
further refine still gets wrong, rather than re-discovering V5's blind spots.

Same cross-theorem-distractor construction as mine_hard_negatives_v3.py, but
K negatives sampled per positive step (not 1) to substantially increase
volume, since v3's single-negative-per-step pass left most of the 438-theorem
corpus's cross product unexplored.

Usage:  PYTORCH_ENABLE_MPS_FALLBACK=1 python -m training.mine_hard_negatives_v4
Writes: datasets/deepseek/hard_negatives_deepseek_v4.json
"""
import json
import os
import random

import torch
from tqdm import tqdm

from prooffilter.lightweight_dual_encoder import LightweightFilterTransformer, DataEncoder

DATA_FILE = "data/minif2f_deepseek_proofs.json"
MODEL_V9_V2 = "models/massive_neural_filter_v9_v2.pth"
VOCAB_FILE = "models/universal_vocab.json"
OUTPUT_FILE = "datasets/deepseek/hard_negatives_deepseek_v4.json"
THRESHOLD = 0.4
SEED = 42
NEG_PER_POSITIVE = 3
MAX_TRIPLETS = 8000

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def main():
    rng = random.Random(SEED)
    theorems = [t for t in json.load(open(DATA_FILE)) if t.get("steps")]
    print(f"{len(theorems)} theorems with segmented steps")

    with open(VOCAB_FILE) as f:
        vocab = json.load(f)
    encoder = DataEncoder(vocab)
    model = LightweightFilterTransformer(len(vocab)).to(device)
    model.load_state_dict(torch.load(MODEL_V9_V2, map_location=device, weights_only=True))
    model.eval()

    candidates = []
    for thm in theorems:
        state = thm["statement"]
        for step in thm["steps"]:
            seen_negs = set()
            for _ in range(NEG_PER_POSITIVE):
                other = theorems[rng.randrange(len(theorems))]
                while other is thm:
                    other = theorems[rng.randrange(len(theorems))]
                neg = other["steps"][rng.randrange(len(other["steps"]))]
                if neg.strip() == step.strip() or neg in seen_negs:
                    continue
                seen_negs.add(neg)
                candidates.append((state, step, neg))
    rng.shuffle(candidates)
    print(f"{len(candidates)} candidate cross-theorem triplets before hard-negative filtering")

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
                "v9_v2_score": score,
                "source": "deepseek_cross_theorem_v4",
            })

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    with open(OUTPUT_FILE, "w") as f:
        json.dump(hard_pairs, f, indent=2)
    print(f"Mined {len(hard_pairs)} domain-matched hard pairs into {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
