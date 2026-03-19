import json
import random
import numpy as np
import os
import pickle
from collections import Counter
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, f1_score

# --- CONFIGURATION (FINE-TUNING) ---
EPOCHS = 10         # More epochs for adaptation
LEARNING_RATE = 0.001 # Standard LR for fine-tuning
BATCH_SIZE = 1000   # Smaller batches for small dataset

# Vocabulary (Must match Pre-training)
VOCAB = [
    "intro", "intros", "exact", "apply", "have", "let", "assumption", "trivial", "exfalso", "contradiction", 
    "simp", "simp_all", "dsimp", "rw", "rewrite", "rfl", "refl", "ring", "ring_nf", "field_simp", "norm_num", "norm_cast",
    "cases", "rcases", "induction", "constructor", "split", "left", "right", "exists", "use", "refine",
    "linarith", "nlinarith", "polyrith", "linear_combination", "gcongr", "positivity", "decide",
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

def load_data(path):
    data = []
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data.append(json.loads(line))
                except: pass
    return data

def finetune_model():
    BASE_MODEL = "model_filter_massive_balanced.pkl"
    FT_TRAIN_FILE = "minif2f_mutations.jsonl"
    TEST_FILE = "test_minif2f_ood.jsonl"
    
    if not os.path.exists(BASE_MODEL):
        print(f"Base model {BASE_MODEL} not found!")
        return

    print(f"Loading Pre-trained Model: {BASE_MODEL}...")
    with open(BASE_MODEL, 'rb') as f:
        clf = pickle.load(f)
    
    print("Loading Fine-Tuning Data (MiniF2F)...")
    train_data = load_data(FT_TRAIN_FILE)
    print(f" loaded {len(train_data)} samples.")
    
    # Load Test Data
    test_data = load_data(TEST_FILE)
    if test_data:
        X_test = [featurize(d) for d in test_data]
        y_test = [d["label"] for d in test_data]
        print(f"Loaded {len(test_data)} OOD Test samples.")

    # Prepare Training Data (Basic Balancing)
    valid_samples = [d for d in train_data if d["label"] == 1]
    invalid_samples = [d for d in train_data if d["label"] == 0]
    
    # Check if we have valid samples
    if not valid_samples:
        print("Warning: No valid samples found in fine-tuning data!")
        return
        
    # Oversample valid to meaningful ratio (1:2)
    balanced_train = invalid_samples + (valid_samples * 10)
    random.shuffle(balanced_train)
    print(f"Balanced Dataset Size: {len(balanced_train)} (Oversampled Valid 10x)")
    
    X_train = [featurize(d) for d in balanced_train]
    y_train = [d["label"] for d in balanced_train]
    
    print(f"Starting Fine-Tuning ({EPOCHS} Epochs)...")
    
    classes = [0, 1]
    
    for epoch in range(EPOCHS):
        print(f"\n--- Epoch {epoch+1} ---")
        
        # Mini-Batch Training
        for i in range(0, len(X_train), BATCH_SIZE):
            X_batch = X_train[i:i+BATCH_SIZE]
            y_batch = y_train[i:i+BATCH_SIZE]
            clf.partial_fit(X_batch, y_batch, classes=classes)
            
        # Evaluate
        if test_data:
            preds = clf.predict(X_test)
            # print(classification_report(y_test, preds, target_names=["Invalid", "Valid"]))
            # Just show recall for brevity
            rec_valid = sum((p==1 and t==1) for p,t in zip(preds, y_test)) / sum(y_test)
            rec_invalid = sum((p==0 and t==0) for p,t in zip(preds, y_test)) / (len(y_test) - sum(y_test))
            print(f"  Valid Recall: {rec_valid:.2%} | Invalid Recall: {rec_invalid:.2%}")

    print("\nFINE-TUNING COMPLETE.")
    
    # Save Fine-Tuned Model
    with open("model_filter_finetuned.pkl", "wb") as f:
        pickle.dump(clf, f)
    print("Saved model to model_filter_finetuned.pkl")

if __name__ == "__main__":
    finetune_model()
