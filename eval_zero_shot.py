import json
import numpy as np
import random
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import recall_score, roc_auc_score
from train_filter import featurize, load_data

def get_family(name):
    if "Nat" in name: return "Nat"
    if "List" in name: return "List"
    if "Bool" in name or "decide" in name: return "Bool"
    return "Logic"

def main():
    print("Loading Massive Dataset...")
    data = load_data("dataset_mutation_expanded_clean.jsonl")
    
    # Stratify by Logic Family
    families = {}
    for e in data:
        fam = get_family(e["theorem_name"])
        if fam not in families: families[fam] = []
        families[fam].append(e)
    
    for fam, entries in families.items():
        print(f"Family {fam}: {len(entries)} samples")

    # SPLIT: Train on Nat + Logic, Test on List + Bool (Truly OOD)
    train_entries = families["Nat"] + families["Logic"]
    test_entries = families["List"] + families["Bool"]
    
    random.shuffle(train_entries)
    random.shuffle(test_entries)
    
    X_train = np.array([featurize(e, "all") for e in train_entries])
    y_train = np.array([e["label"] for e in train_entries])
    
    X_test = np.array([featurize(e, "all") for e in test_entries])
    y_test = np.array([e["label"] for e in test_entries])
    
    print(f"\nTraining on {len(train_entries)} samples (Nat/Logic)")
    print(f"Testing on {len(test_entries)} samples (List/Bool) - NO STRUCTURAL OVERLAP")
    
    model = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    
    probs = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, probs)
    
    print("\n--- ZERO-SHOT GENERALIZATION (Critique 4 & 5 Fix) ---")
    print(f"Test AUC-ROC (Truly Unseen Families): {auc:.4f}")
    
    # Retention Analysis
    from train_filter import get_metrics_at_retention
    print(f"\nRetention Analysis (Test Set):")
    print(f"{'Retention %':<12} | {'Survival %':<12} | {'Recall'}")
    for k in [0.1, 0.2, 0.3]:
        rec, sur = get_metrics_at_retention(probs, test_entries, k)
        print(f"{k*100:>10.0f}% | {sur*100:>11.1f}% | {rec:.4f}")

if __name__ == "__main__":
    main()
