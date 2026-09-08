"""Compare V5 / V9 (original) / V9-v2 (retrained on length-matched hard negatives)
on three probes: DeepSeek-Prover-V2 long structured GT steps, Mathlib-native long
structured steps, and hallucinated candidates. Diagnoses whether the original V9
inversion (GT scored below hallucinations on long structured proofs) is fixed.

Usage:  PYTORCH_ENABLE_MPS_FALLBACK=1 python -m evals.diagnose_v9_v2
"""
import json
import random
import statistics
import sys

import torch

from prooffilter.lightweight_dual_encoder import LightweightFilterTransformer, DataEncoder

VOCAB_FILE = "models/universal_vocab.json"
MODELS = {
    "v5": "models/massive_neural_filter.pth",
    "v9_orig": "models/massive_neural_filter_v9_elite.pth",
    "v9_v2": "models/massive_neural_filter_v9_v2.pth",
}
HALLUCINATED = ["apply fake_lemma_xyz", "rw [h_nonexistent_99]", "exact h_gone", "simp [h_fake]"]

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load(path, vocab_size):
    m = LightweightFilterTransformer(vocab_size).to(device)
    m.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    m.eval()
    return m


def score(model, encoder, state, tac):
    ids, seg = encoder.encode(state, tac)
    with torch.no_grad():
        return torch.sigmoid(model(ids.to(device), seg.to(device))).item()


def main():
    with open(VOCAB_FILE) as f:
        vocab = json.load(f)
    encoder = DataEncoder(vocab)
    models = {name: load(path, len(vocab)) for name, path in MODELS.items()}

    random.seed(0)
    with open("backend/raw/mathlib_massive_all.json") as f:
        mathlib = json.load(f)
    random.shuffle(mathlib)
    long_native = []
    for thm in mathlib:
        for step in thm.get("proof_steps", []):
            tac = step.get("tactic", "")
            if "\n" in tac and len(tac) > 100:
                long_native.append((step.get("state_before", ""), tac))
        if len(long_native) >= 60:
            break

    with open("data/minif2f_deepseek_proofs.json") as f:
        ds = json.load(f)
    random.shuffle(ds)
    long_ds = []
    for thm in ds:
        for step in thm.get("steps", []):
            if len(step) > 100:
                long_ds.append((thm["statement"], step))
        if len(long_ds) >= 60:
            break

    print(f"{'Model':<10} {'Native-long GT':>15} {'DeepSeek-long GT':>18} {'Hallucinated':>14} {'DS-GT<0.1 (%)':>15}")
    for name, model in models.items():
        native_scores = [score(model, encoder, s, t) for s, t in long_native]
        ds_scores = [score(model, encoder, s, t) for s, t in long_ds]
        halluc_scores = []
        for s, _ in long_ds[:30]:
            for h in HALLUCINATED:
                halluc_scores.append(score(model, encoder, s, h))
        inverted_pct = 100 * sum(1 for x in ds_scores if x < 0.1) / len(ds_scores)
        print(f"{name:<10} {statistics.mean(native_scores):>15.3f} {statistics.mean(ds_scores):>18.3f} "
              f"{statistics.mean(halluc_scores):>14.3f} {inverted_pct:>15.1f}")


if __name__ == "__main__":
    main()
