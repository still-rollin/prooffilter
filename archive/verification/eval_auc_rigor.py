from sklearn.metrics import roc_auc_score, precision_recall_curve
import joblib
import numpy as np
import os
from verification.re_eval_core import featurize, load_data

MODEL_PATH = "gatekeeper_model_expanded.pkl"
DATA_CLEAN_PATH = "dataset_mutation_expanded_clean.jsonl"

def main():
    if not os.path.exists(MODEL_PATH): return
    model = joblib.load(MODEL_PATH)
    data = load_data(DATA_CLEAN_PATH)
    
    all_thms = sorted(list(set(e["theorem_name"] for e in data)))
    np.random.seed(42)
    np.random.shuffle(all_thms)
    test_thms = set(all_thms[int(0.8 * len(all_thms)):])
    test_entries = [e for e in data if e["theorem_name"] in test_thms]
    
    X = np.array([featurize(e) for e in test_entries])
    probs = model.predict_proba(X)[:, 1]
    labels = np.array([e["label"] for e in test_entries])
    
    auc = roc_auc_score(labels, probs)
    print(f"\n[Rigor Check] AUC-ROC: {auc:.4f}")
    
    # Precision-Recall stats
    precision, recall, thresholds = precision_recall_curve(labels, probs)
    # Find max recall at 100% precision
    max_rec_at_100_prec = max([r for p, r in zip(precision, recall) if p >= 0.999] or [0])
    print(f"[Rigor Check] Max Recall @ 100% Prec: {max_rec_at_100_prec:.4f}")

if __name__ == "__main__":
    main()
