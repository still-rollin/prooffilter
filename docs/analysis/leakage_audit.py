import json
import numpy as np
from difflib import SequenceMatcher

def structural_hash(tactics):
    # Convert tactics to a normalized string of heads
    heads = []
    for t in tactics:
        head = t.strip().split()[0].lower()
        heads.append(head)
    return " ".join(heads)

def similarity(a, b):
    return SequenceMatcher(None, a, b).ratio()

def main():
    with open("dataset_mutation_expanded_clean.jsonl") as f:
        data = [json.loads(line) for line in f]
    
    # Get unique theorems and their "gold" proofs
    thm_to_gold = {}
    for e in data:
        if e["source"] == "gold":
            thm_to_gold[e["theorem_name"]] = structural_hash(e["raw_tactics"])
    
    thms = sorted(list(thm_to_gold.keys()))
    # Split as in train_filter.py (80/20)
    import random
    random.seed(42)
    random.shuffle(thms)
    train_thms = thms[:int(0.8 * len(thms))]
    test_thms = thms[int(0.8 * len(thms)):]
    
    print(f"--- Leakage Audit (Critique 4) ---")
    print(f"Train Theorems: {len(train_thms)}, Test Theorems: {len(test_thms)}")
    
    max_sims = []
    for te in test_thms:
        test_gold = thm_to_gold[te]
        # Find most similar proof in training set
        sims = [similarity(test_gold, thm_to_gold[tr]) for tr in train_thms]
        max_sim = max(sims) if sims else 0
        max_sims.append(max_sim)
        # print(f"Test Thm: {te} | Max Train Similarity: {max_sim:.4f}")
    
    avg_max_sim = np.mean(max_sims)
    print(f"\nAverage Maximum Structural Similarity: {avg_max_sim:.4f}")
    
    if avg_max_sim > 0.8:
        print("WARNING: High structural overlap detected. Test set is too similar to training set.")
    else:
        print("RESULT: Test set is structurally distinct. Generalization claims may be valid.")

if __name__ == "__main__":
    main()
