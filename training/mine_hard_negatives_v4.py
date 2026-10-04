"""V4: larger-volume domain-matched hard-negative mining, scored against
V9-v2 (not V5) so the "hard" filter targets what the model we are about to
further refine still gets wrong, rather than re-discovering V5's blind spots.

Same cross-theorem-distractor construction as mine_hard_negatives_v3.py, but
K negatives sampled per positive step (not 1) to substantially increase
volume, since v3's single-negative-per-step pass left most of the 438-theorem
corpus's cross product unexplored.

THEOREM-LEVEL HOLDOUT (added 2026-10-04, code-release audit): this file and
evals/prover_loop_seeded.py / eval_v9_v3_survival.py (Table 3) both draw from
the same 438-theorem data/minif2f_deepseek_proofs.json. Mining negatives from
every theorem and then evaluating path survival on every theorem meant V9-v4
was fine-tuned on hard negatives built from theorems it was later "tested" on
-- a genuine train/test overlap, not a held-out result. Fixed by splitting
the 438 theorems once, deterministically, into HOLDOUT_FRAC held out for eval
and the rest for mining; only TRAIN theorems are used as either a positive's
context or a negative's source below. The split is written to HOLDOUT_FILE so
every downstream eval script restricts itself to the same held-out theorems.

Usage:  PYTORCH_ENABLE_MPS_FALLBACK=1 python -m training.mine_hard_negatives_v4
Writes: datasets/deepseek/hard_negatives_deepseek_v4.json,
        logs/holdout_theorems_v4.json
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
HOLDOUT_FILE = "logs/holdout_theorems_v4.json"
THRESHOLD = 0.4
SEED = 42
HOLDOUT_FRAC = 0.2
NEG_PER_POSITIVE = 3
MAX_TRIPLETS = 8000

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def main():
    rng = random.Random(SEED)
    all_theorems = [t for t in json.load(open(DATA_FILE)) if t.get("steps")]
    names = sorted(t["name"] for t in all_theorems)
    split_rng = random.Random(SEED)
    split_rng.shuffle(names)
    n_holdout = max(1, int(len(names) * HOLDOUT_FRAC))
    holdout_names = set(names[:n_holdout])
    train_names = set(names[n_holdout:])
    os.makedirs(os.path.dirname(HOLDOUT_FILE), exist_ok=True)
    with open(HOLDOUT_FILE, "w") as f:
        json.dump({"seed": SEED, "holdout_frac": HOLDOUT_FRAC,
                   "holdout_names": sorted(holdout_names),
                   "train_names": sorted(train_names)}, f, indent=2)
    print(f"Theorem-level split: {len(train_names)} train / {len(holdout_names)} "
          f"held out (logged to {HOLDOUT_FILE}); mining only from train theorems.")

    theorems = [t for t in all_theorems if t["name"] in train_names]
    print(f"{len(theorems)} train theorems with segmented steps "
          f"({len(all_theorems) - len(theorems)} held out for Table 3)")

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
