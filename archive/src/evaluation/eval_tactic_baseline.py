import json
import numpy as np
from collections import Counter
from sklearn.metrics import recall_score, roc_auc_score
from train_filter import load_data
from generate_data import tokenize

def main():
    print("Loading datasets for Tactic Predictor Baseline...")
    mutations = load_data("dataset_mutation_expanded_clean.jsonl")
    
    # Train/Test Split
    train_size = int(0.8 * len(mutations))
    train_data = mutations[:train_size]
    test_data = mutations[train_size:]
    
    # 1. Build Unigram Tactic Model (Tactic Predictor)
    all_train_tacs = []
    for e in train_data:
        if e["label"] == 1: # Learn from valid proofs only
            all_train_tacs.extend(e["tokenized_tactics"])
    
    tactic_counts = Counter(all_train_tacs)
    total_tacs = sum(tactic_counts.values())
    tactic_probs = {tac: count / total_tacs for tac, count in tactic_counts.items()}
    default_prob = 1 / (total_tacs + 1)
    
    def score_proof(tokens):
        # Product of probabilities (log sum)
        if not tokens: return 0.0
        return np.mean([tactic_probs.get(t, default_prob) for t in tokens])

    # 2. Evaluate
    y_test = np.array([e["label"] for e in test_data])
    probs_baseline = np.array([score_proof(e["tokenized_tactics"]) for e in test_data])
    
    auc_baseline = roc_auc_score(y_test, probs_baseline)
    
    # Compare with our best MLP
    from sklearn.neural_network import MLPClassifier
    from train_filter import featurize
    X_train = np.array([featurize(e, "all") for e in train_data])
    y_train = np.array([e["label"] for e in train_data])
    model = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    
    X_test = np.array([featurize(e, "all") for e in test_data])
    probs_mlp = model.predict_proba(X_test)[:, 1]
    auc_mlp = roc_auc_score(y_test, probs_mlp)
    
    print("\n--- Tactic Predictor Baseline Comparison (Critique 3) ---")
    print(f"Heuristic             | AUC-ROC")
    print(f"--------------------------------")
    print(f"Tactic Frequency (LM) | {auc_baseline:.4f}")
    print(f"Structural Gatekeeper | {auc_mlp:.4f}")
    print(f"\nMargin over baseline: {auc_mlp - auc_baseline:.4f}")

if __name__ == "__main__":
    main()
