import json
import joblib
import numpy as np
import os
from collections import Counter
from typing import List, Dict

# --- CONFIGURATION ---
MODEL_PATH = "gatekeeper_model_expanded.pkl"
DATA_CLEAN_PATH = "dataset_mutation_expanded_clean.jsonl"
OOD_DATA_PATH = "dataset_mutation_long.jsonl"

VOCAB = ["intro", "intros", "simp", "assumption", "cases", "constructor", "repeat", "rfl", "rw", "specialize", "apply", "left", "right", "trivial", "induction"]
BIGRAM_PAIRS = [
    ("intro", "simp"), ("intro", "constructor"), ("intro", "cases"),
    ("cases", "simp"), ("cases", "constructor"), ("cases", "assumption"),
    ("constructor", "intro"), ("constructor", "assumption"), ("constructor", "simp"),
    ("rw", "rw"), ("rw", "simp"), ("simp", "simp"),
    ("repeat", "constructor"), ("repeat", "cases"), ("specialize", "cases")
]

def load_data(path):
    data = []
    if not os.path.exists(path): return []
    with open(path) as f:
        for line in f:
            data.append(json.loads(line))
    return data

def featurize(entry: Dict):
    tokens = entry.get("tokenized_tactics", [])
    raw_tacs = entry.get("raw_tactics", [])
    num_steps = len(tokens)
    
    ends_with_terminal = 1 if tokens and tokens[-1] in ["simp", "rfl", "assumption", "trivial"] else 0
    length_feats = [num_steps, sum(len(t) for t in raw_tacs)]
    counts = Counter(tokens)
    bot = [counts.get(tac, 0) for tac in VOCAB]
    token_pairs = list(zip(tokens[:-1], tokens[1:]))
    bigrams = [token_pairs.count(p) for p in BIGRAM_PAIRS]
    unk_ratio = counts.get("UNK", 0) / num_steps if num_steps > 0 else 0
    unk_early = 1 if "UNK" in tokens[:2] else 0
    starts_with_intro = 1 if tokens and tokens[0] in ["intro", "intros"] else 0
    
    return length_feats + bot + bigrams + [unk_ratio, unk_early, starts_with_intro, ends_with_terminal]

def get_metrics_at_retention(probs, entries, k):
    thm_to_attempts = {}
    for i, entry in enumerate(entries):
        n = entry["theorem_name"]
        if n not in thm_to_attempts: thm_to_attempts[n] = []
        thm_to_attempts[n].append({"score": probs[i], "label": entry["label"]})
    
    total_valid = sum(1 for e in entries if e["label"] == 1)
    preserved_v = 0
    survivals = 0
    
    for thm, atts in thm_to_attempts.items():
        sorted_atts = sorted(atts, key=lambda x: x["score"], reverse=True)
        num_keep = max(1, int(len(atts) * k))
        kept = sorted_atts[:num_keep]
        preserved_v += sum(1 for a in kept if a["label"] == 1)
        if any(a["label"] == 1 for a in kept): survivals += 1
        
    recall = preserved_v / total_valid if total_valid > 0 else 0
    survival_rate = survivals / len(thm_to_attempts) if thm_to_attempts else 0
    return recall, survival_rate

def run_ood_test(model):
    print("\n--- OOD Complexity Stress Test (Long Items) ---")
    ood_data = load_data(OOD_DATA_PATH)
    if not ood_data: return "N/A"
    
    X_ood = np.array([featurize(e) for e in ood_data])
    probs = model.predict_proba(X_ood)[:, 1]
    rec, sur = get_metrics_at_retention(probs, ood_data, 0.3)
    print(f"OOD Survival @ 30%: {sur*100:.1f}%")
    print(f"OOD Recall @ 30%: {rec:.3f}")
    return f"{sur*100:.1f}% ({rec:.3f})"

def run_calibration_check(model, test_entries):
    print("\n--- Calibration Check ---")
    X = np.array([featurize(e) for e in test_entries])
    probs = model.predict_proba(X)[:, 1]
    labels = np.array([e["label"] for e in test_entries])
    
    results = []
    bins = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    for i in range(len(bins)-1):
        idx = (probs >= bins[i]) & (probs < bins[i+1])
        if np.any(idx):
            actual = np.mean(labels[idx])
            print(f"Bin {bins[i]:.1f}-{bins[i+1]:.1f}: Mean Prob={np.mean(probs[idx]):.2f}, Actual Success={actual:.3f}")
            results.append(f"{bins[i]:.1f}-{bins[i+1]:.1f}: {actual*100:.1f}%")
    return results

def main():
    model = joblib.load(MODEL_PATH)
    data = load_data(DATA_CLEAN_PATH)
    
    # Same split logic as train_filter_expanded.py
    all_thms = sorted(list(set(e["theorem_name"] for e in data)))
    np.random.seed(42)
    np.random.shuffle(all_thms)
    split_idx = int(0.8 * len(all_thms))
    test_thms = set(all_thms[split_idx:])
    test_entries = [e for e in data if e["theorem_name"] in test_thms]
    
    print(f"Evaluating on {len(test_thms)} test theorems...")
    
    X_test = np.array([featurize(e) for e in test_entries])
    probs = model.predict_proba(X_test)[:, 1]
    
    print("\n--- Efficiency-Safety Frontier (IID) ---")
    frontier = []
    for k in [0.1, 0.2, 0.3, 0.4, 0.5]:
        rec, sur = get_metrics_at_retention(probs, test_entries, k)
        print(f"Retention {k*100:2.0f}% | Survival: {sur*100:5.1f}% | Recall: {rec:.3f}")
        frontier.append((k, sur, rec))
        
    run_ood_test(model)
    run_calibration_check(model, test_entries)

if __name__ == "__main__":
    main()
