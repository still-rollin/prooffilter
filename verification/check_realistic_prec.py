import joblib
import numpy as np
import json
from verification.re_eval_core import featurize, load_data

def main():
    model = joblib.load('gatekeeper_model_expanded.pkl')
    data = load_data('search_artifacts_realistic.jsonl')
    
    # Standardize featurization
    for e in data:
        e['tokenized_tactics'] = [t.lower() for t in e['raw_tactics']]
        
    X = np.array([featurize(e) for e in data])
    probs = model.predict_proba(X)[:, 1]
    
    threshold = 0.8
    preds = (probs > threshold).astype(int)
    labels = np.array([e['label'] for e in data])
    
    tp = np.sum((preds == 1) & (labels == 1))
    fp = np.sum((preds == 1) & (labels == 0))
    tn = np.sum((preds == 0) & (labels == 0))
    fn = np.sum((preds == 0) & (labels == 1))
    
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0
    print(f"Realistic Search Precision (@ tau={threshold}): {prec*100:.2f}%")
    print(f"TP: {tp}, FP: {fp}, TN: {tn}, FN: {fn}")

if __name__ == "__main__":
    main()
