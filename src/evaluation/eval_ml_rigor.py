import json
import numpy as np
import random
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, f1_score
from train_filter import load_data, featurize

def main():
    print("Loading Massive Dataset for ML Baseline Suite...")
    data = load_data("dataset_mutation_expanded_clean.jsonl")
    
    # 80/20 split
    random.seed(42)
    random.shuffle(data)
    split = int(0.8 * len(data))
    train_data = data[:split]
    test_data = data[split:]
    
    y_train = np.array([e["label"] for e in train_data])
    y_test = np.array([e["label"] for e in test_data])
    
    # Feature sets to test
    # 1. Frequency Only (Counts)
    # 2. Structure Only (Bigrams + Length)
    # 3. All (Counts + Bigrams + Length + Positional)
    
    modes = ["counts", "transitions", "all"]
    results = {}

    for mode in modes:
        print(f"\n--- Feature Mode: {mode.upper()} ---")
        X_train = np.array([featurize(e, mode) for e in train_data])
        X_test = np.array([featurize(e, mode) for e in test_data])
        
        # Baselines
        models = {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
            "MLP (Current)": MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=1000, random_state=42)
        }
        
        mode_results = {}
        for name, clf in models.items():
            clf.fit(X_train, y_train)
            probs = clf.predict_proba(X_test)[:, 1]
            auc = roc_auc_score(y_test, probs)
            mode_results[name] = auc
            print(f"{name:<20} | AUC-ROC: {auc:.4f}")
        
        results[mode] = mode_results

    print("\n--- FINAL ML BASELINE COMPARISON ---")
    print(f"{'Feature Set':<15} | {'LogReg':<8} | {'RF':<8} | {'MLP (Current)'}")
    print("-" * 50)
    for mode in modes:
        r = results[mode]
        print(f"{mode:<15} | {r['Logistic Regression']:>8.4f} | {r['Random Forest']:>8.4f} | {r['MLP (Current)']:>8.4f}")

    # Conclusion on "Structural Insight"
    freq_best = results["counts"]["MLP (Current)"]
    struct_best = results["all"]["MLP (Current)"]
    margin = struct_best - freq_best
    print(f"\nStructural Margin (Structure+Freq vs. Freq Only): {margin:.4f}")
    if margin > 0.1:
        print("CONCLUSION: Structural insight (bigrams/position) provides a MAJOR boost over pure tactic frequency.")
    else:
        print("CONCLUSION: Performance is largely driven by tactic frequencies.")

if __name__ == "__main__":
    main()
