import json
import random
import numpy as np
import os
import joblib
from collections import Counter
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report
from typing import List, Dict

# --- CONFIGURATION ---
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

def featurize(entry: Dict, mode="all"):
    tokens = entry.get("tokenized_tactics", [])
    raw_tacs = entry.get("raw_tactics", [])
    num_steps = len(tokens)
    
    ends_with_terminal = 1 if tokens and tokens[-1] in ["simp", "rfl", "assumption", "trivial"] else 0
    if mode == "terminal": return [ends_with_terminal]

    length_feats = [num_steps, sum(len(t) for t in raw_tacs)]
    if mode == "length": return length_feats

    counts = Counter(tokens)
    bot = [counts.get(tac, 0) for tac in VOCAB]
    if mode == "counts": return bot 

    token_pairs = list(zip(tokens[:-1], tokens[1:]))
    bigrams = [token_pairs.count(p) for p in BIGRAM_PAIRS]
    if mode == "transitions": return bot + bigrams

    unk_ratio = counts.get("UNK", 0) / num_steps if num_steps > 0 else 0
    unk_early = 1 if "UNK" in tokens[:2] else 0
    starts_with_intro = 1 if tokens and tokens[0] in ["intro", "intros"] else 0
    
    full = length_feats + bot + bigrams + [unk_ratio, unk_early, starts_with_intro, ends_with_terminal]
    return full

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

def main():
    data = load_data("dataset_mutation_expanded_clean.jsonl")
    if not data:
        print("Error: No data loaded.")
        return

    all_thms = sorted(list(set(e["theorem_name"] for e in data)))
    print(f"Total Unique Theorems in Expanded Dataset: {len(all_thms)}")
    
    random.seed(42)
    random.shuffle(all_thms)
    
    # Split: 80% Train, 20% Test
    split_idx = int(0.8 * len(all_thms))
    train_thms = set(all_thms[:split_idx])
    test_thms = set(all_thms[split_idx:])
    
    train_entries = [e for e in data if e["theorem_name"] in train_thms]
    test_entries = [e for e in data if e["theorem_name"] in test_thms]
    
    print(f"Training on {len(train_thms)} theorems ({len(train_entries)} attempts)")
    print(f"Testing on {len(test_thms)} theorems ({len(test_entries)} attempts)")
    
    X_train = np.array([featurize(e, "all") for e in train_entries])
    y_train = np.array([e["label"] for e in train_entries])
    
    X_test = np.array([featurize(e, "all") for e in test_entries])
    y_test = np.array([e["label"] for e in test_entries])
    
    print("\nTraining MLP model...")
    model = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    
    # Save model
    joblib.dump(model, "gatekeeper_model_expanded.pkl")
    print("Model saved to gatekeeper_model_expanded.pkl")
    
    # Eval
    probs = model.predict_proba(X_test)[:, 1]
    
    print("\n--- RESULTS: EXPANDED DATASET ---")
    for k in [0.1, 0.2, 0.3]:
        rec, sur = get_metrics_at_retention(probs, test_entries, k)
        print(f"Retention {k*100:2.0f}% | Recall: {rec:.3f} | Theorem Survival: {sur*100:.1f}%")

    print("\nClassification Report (Binary):")
    preds = model.predict(X_test)
    print(classification_report(y_test, preds))

if __name__ == "__main__":
    main()
