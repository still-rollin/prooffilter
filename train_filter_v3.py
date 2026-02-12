import json
import random
import numpy as np
import os
from collections import Counter
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report
import pickle

BATCH_SIZE = 10000 
EPOCHS = 3

# Vocab and Bigrams (Same as prior)
VOCAB = [
    # Logic
    "intro", "intros", "exact", "apply", "have", "let", "assumption", "trivial", "exfalso", "contradiction", 
    # Simplification
    "simp", "simp_all", "dsimp", "rw", "rewrite", "rfl", "refl", "ring", "ring_nf", "field_simp", "norm_num", "norm_cast",
    # Structure
    "cases", "rcases", "induction", "constructor", "split", "left", "right", "exists", "use", "refine",
    # Solvers
    "linarith", "nlinarith", "polyrith", "linear_combination", "gcongr", "positivity", "decide",
    # Misc
    "specialize", "clear", "subst", "rename_i", "repeat", "all_goals"
]

BIGRAM_PAIRS = [
    ("intro", "simp"), ("intros", "simp"), ("intro", "linarith"), ("intros", "linarith"),
    ("have", "linarith"), ("have", "ring"), ("rw", "simp"), ("rw", "rw"), ("rw", "ring"),
    ("simp", "ring"), ("simp", "linarith"), ("cases", "simp"), ("cases", "linarith"),
    ("constructor", "intro"), ("constructor", "simp")
]

def featurize(entry):
    tokens = []
    try:
        proof = entry.get("proof", "")
        steps = proof.replace(';', '\n').split('\n')
        for step in steps:
            s = step.strip().split(' ')
            if s[0]: tokens.append(s[0].split('[')[0])
    except: pass
    
    num_steps = len(tokens)
    terminals = {"simp", "rfl", "assumption", "trivial", "linarith", "nlinarith", "ring", "norm_num", "decide"}
    ends_with_terminal = 1 if tokens and tokens[-1] in terminals else 0
    counts = Counter(tokens)
    bot = [counts.get(tac, 0) for tac in VOCAB]
    token_pairs = list(zip(tokens[:-1], tokens[1:]))
    bigrams = [token_pairs.count(p) for p in BIGRAM_PAIRS]
    return [num_steps, ends_with_terminal] + bot + bigrams

def train_balanced_model():
    TRAIN_FILE = "dataset_massive_training.jsonl"
    TEST_FILE = "test_minif2f_ood.jsonl"
    
    # Initialize Model for Partial Fit
    clf = MLPClassifier(hidden_layer_sizes=(256, 128, 64), max_iter=1, warm_start=True, random_state=42)
    classes = [0, 1]

    # Load Test Data
    X_test, y_test = [], []
    if os.path.exists(TEST_FILE):
        with open(TEST_FILE, 'r', encoding='utf-8') as f:
            for line in f:
                d = json.loads(line)
                X_test.append(featurize(d))
                y_test.append(d["label"])
        print(f"Loaded {len(X_test)} OOD Test samples.")

    print(f"Starting Balanced Training ({EPOCHS} Epochs)...")

    for epoch in range(EPOCHS):
        print(f"\n=== EPOCH {epoch+1} ===")
        processed = 0
        batch_valid = []
        batch_invalid = []
        
        with open(TRAIN_FILE, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    entry = json.loads(line)
                    if entry["label"] == 1:
                        batch_valid.append(entry)
                    else:
                        batch_invalid.append(entry)
                except: continue
                
                # Dynamic Balancing Logic
                # Wait until we have enough invalids to create a batch (or end of file)
                if len(batch_invalid) >= BATCH_SIZE or len(batch_valid) >= BATCH_SIZE:
                    
                    # Target ratio: 1:1 or 1:2 Valid:Invalid
                    # But we only have 64k Valid vs 310k Invalid in total.
                    # We must REUSE valid samples.
                    
                    target_valid_count = len(batch_invalid) // 2  # 1 Valid per 2 Invalid
                    if target_valid_count < 1: target_valid_count = 1
                    
                    current_valid = batch_valid * (target_valid_count // len(batch_valid) + 1)
                    current_valid = current_valid[:target_valid_count]
                    
                    balanced_batch = batch_invalid + current_valid
                    random.shuffle(balanced_batch)
                    
                    X_batch = [featurize(d) for d in balanced_batch]
                    y_batch = [d["label"] for d in balanced_batch]
                    
                    clf.partial_fit(X_batch, y_batch, classes=classes)
                    
                    processed += len(balanced_batch)
                    print(f"  Processed ~{processed} balanced samples...", end='\r')
                    
                    # Clear invalid buffer, KEEP valid buffer (looping it)
                    # To simulate oversampling valid across the epoch
                    batch_invalid = []
                    # Keep some valids to mix with next batch of invalids
                    if len(batch_valid) > 5000: # Limit memory usage
                        batch_valid = batch_valid[-5000:]
                        
        print(f"\nEpoch {epoch+1} Complete.")
        
        if X_test:
            preds = clf.predict(X_test)
            print(classification_report(y_test, preds, target_names=["Invalid", "Valid"]))

    with open("model_filter_massive_balanced.pkl", "wb") as f:
        pickle.dump(clf, f)
    print("Saved balanced model.")

if __name__ == "__main__":
    train_balanced_model()
