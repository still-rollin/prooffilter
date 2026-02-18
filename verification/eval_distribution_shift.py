import json
import numpy as np
import pickle
from sklearn.metrics import recall_score, roc_auc_score
from train_filter import load_data, featurize

def main():
    # 1. Load the trained MLP
    print("Loading datasets...")
    mutations = load_data("dataset_mutation_expanded_clean.jsonl")
    artifacts = load_data("search_artifacts_v2.jsonl")
    
    print(f"Mutations: {len(mutations)} samples, {sum(1 for e in mutations if e['label']==1)} positives")
    print(f"Artifacts: {len(artifacts)} samples, {sum(1 for e in artifacts if e['label']==1)} positives")
    
    # Retrain MLP on filtered training set to be sure
    from sklearn.neural_network import MLPClassifier
    
    train_size = int(0.8 * len(mutations))
    X_train = np.array([featurize(e, "all") for e in mutations[:train_size]])
    y_train = np.array([e["label"] for e in mutations[:train_size]])
    
    model = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    
    # 2. Evaluate on Mutation Test Set
    X_mut_test = np.array([featurize(e, "all") for e in mutations[train_size:]])
    y_mut_test = np.array([e["label"] for e in mutations[train_size:]])
    probs_mut = model.predict_proba(X_mut_test)[:, 1]
    auc_mut = roc_auc_score(y_mut_test, probs_mut)
    
    # 3. Evaluate on Search Artifacts (OOD)
    X_art = np.array([featurize(e, "all") for e in artifacts])
    y_art = np.array([e["label"] for e in artifacts])
    probs_art = model.predict_proba(X_art)[:, 1]
    auc_art = roc_auc_score(y_art, probs_art)
    
    print("\n--- Distribution Shift Analysis (Critique 2) ---")
    print(f"Dataset             | AUC-ROC")
    print(f"--------------------------------")
    print(f"Synthetic Mutations | {auc_mut:.4f}")
    print(f"Live Search Traces  | {auc_art:.4f}")
    
    # Calculate performance gap
    gap = auc_mut - auc_art
    print(f"\nPerformance Gap: {gap:.4f}")
    if gap > 0.1:
        print("WARNING: Significant distribution shift detected. Critique 2 is VALID.")
    else:
        print("RESULT: Model generalizes well to live search traces. Critique 2 DISPROVEN.")

if __name__ == "__main__":
    main()
