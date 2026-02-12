import json
import random
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report
from collections import Counter

DATA_FILE = "minif2f_formatted.json"

VOCAB = [
    "intro", "intros", "exact", "apply", "have", "simp", "rw", "rfl", "linarith", "ring", "norm_num", "cases", "induction", 
    "add_comm", "mul_assoc", "le_refl", "eq_self_iff_true"
]

def load_data():
    try:
        with open(DATA_FILE, 'r') as f:
            raw = json.load(f)
    except: return []
    
    samples = []
    for item in raw:
        proof = item.get("proof", "")
        if len(proof) > 5:
            # Valid
            samples.append({"proof": proof, "label": 1})
            
            # Invalid (Shuffle words)
            words = proof.split() 
            if len(words) > 3:
                random.shuffle(words)
                samples.append({"proof": " ".join(words), "label": 0})
                
    random.shuffle(samples)
    return samples

def featurize(text):
    # Bag of Words (Simple Count)
    tokens = text.replace(';', ' ').replace('[',' ').replace(']',' ').split()
    counts = Counter(tokens)
    vec = [counts.get(v, 0) for v in VOCAB]
    # Add length feature
    vec.append(len(tokens))
    return vec

def run_mlp():
    data = load_data()
    if not data: return
    
    print(f"Loaded {len(data)} samples (Balanced).")
    
    X = [featurize(d["proof"]) for d in data]
    y = [d["label"] for d in data]
    
    split = int(0.8 * len(data))
    X_train, y_train = X[:split], y[:split]
    X_test, y_test = X[split:], y[split:]
    
    print("Training MLP (Bag-of-Words)...")
    clf = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
    clf.fit(X_train, y_train)
    
    print("Evaluating...")
    preds = clf.predict(X_test)
    print(classification_report(y_test, preds, target_names=["Invalid", "Valid"]))

if __name__ == "__main__":
    run_mlp()
