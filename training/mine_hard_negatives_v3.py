"""Mine domain-matched hard negatives from DeepSeek-Prover-V2 long structured
steps (data/minif2f_deepseek_proofs.json), instead of APRIL's Mathlib-native
short tactics.

Root cause #2 of the V9 inversion (see paper Sec. "Ablation: When Adversarial
Refinement Inverts") is a domain/style shift: APRIL's negatives are all short,
Mathlib-native tactics, so V9's hard-negative fine-tuning never exposed it to
DeepSeek-style long `have`-block steps -- exactly the distribution it inverts
on. This miner closes that gap directly: for each theorem's real proof step
(the positive), the negative is a real step borrowed from a DIFFERENT
theorem -- syntactically valid, well-formed, but wrong for this goal. This is
the exact cross-theorem-distractor pattern already used as the hardest noise
class in the survival eval (evals/prover_loop_seeded.py), so training on it
directly targets what the benchmark stresses.

Usage:  PYTORCH_ENABLE_MPS_FALLBACK=1 python -m training.mine_hard_negatives_v3
Writes: datasets/deepseek/hard_negatives_deepseek_v3.json
"""
import json
import os
import random

import torch
from tqdm import tqdm

from prooffilter.lightweight_dual_encoder import LightweightFilterTransformer, DataEncoder

DATA_FILE = "data/minif2f_deepseek_proofs.json"
MODEL_V5 = "models/massive_neural_filter.pth"
VOCAB_FILE = "models/universal_vocab.json"
OUTPUT_FILE = "datasets/deepseek/hard_negatives_deepseek_v3.json"
THRESHOLD = 0.4  # keep only pairs V5 already scores confidently wrong on
SEED = 42
MAX_TRIPLETS = 4000

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def main():
    rng = random.Random(SEED)
    theorems = [t for t in json.load(open(DATA_FILE)) if t.get("steps")]
    print(f"{len(theorems)} theorems with segmented steps")

    with open(VOCAB_FILE) as f:
        vocab = json.load(f)
    encoder = DataEncoder(vocab)
    model = LightweightFilterTransformer(len(vocab)).to(device)
    model.load_state_dict(torch.load(MODEL_V5, map_location=device, weights_only=True))
    model.eval()

    candidates = []
    for ti, thm in enumerate(theorems):
        state = thm["statement"]
        for step in thm["steps"]:
            other = theorems[rng.randrange(len(theorems))]
            while other is thm:
                other = theorems[rng.randrange(len(theorems))]
            neg = other["steps"][rng.randrange(len(other["steps"]))]
            if neg.strip() == step.strip():
                continue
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
                "v5_score": score,
                "source": "deepseek_cross_theorem",
            })

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    with open(OUTPUT_FILE, "w") as f:
        json.dump(hard_pairs, f, indent=2)
    print(f"Mined {len(hard_pairs)} domain-matched hard pairs into {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
