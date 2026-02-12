import json
import random
import numpy as np
import os
from collections import Counter
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score
from typing import List, Dict

# --- CONFIGURATION V2 ---
# Expanded Vocabulary including Mathlib + MiniF2F tactics
VOCAB = [
    # Standard Logic
    "intro", "intros", "exact", "apply", "cal", "have", "let",
    "assumption", "trivial", "exfalso", "contradiction", 
    
    # Simplification & Rewriting
    "simp", "simp_all", "dsimp", "rw", "rewrite", "rfl", "refl", 
    "ring", "ring_nf", "field_simp", "norm_num", "norm_cast",
    
    # Structure
    "cases", "rcases", "induction", "constructor", "split", 
    "left", "right", "exists", "use", "refine",
    
    # Arithmetic & Solvers
    "linarith", "nlinarith", "polyrith", "linear_combination",
    "gcongr", "positivity", "decide",
    
    # Misc
    "specialize", "clear", "subst", "rename_i", "repeat", "all_goals"
]

# Expanded Bigram Pairs (Transitions)
BIGRAM_PAIRS = [
    ("intro", "simp"), ("intros", "simp"), 
    ("intro", "linarith"), ("intros", "linarith"),
    ("have", "linarith"), ("have", "ring"),
    ("rw", "simp"), ("rw", "rw"), ("rw", "ring"),
    ("simp", "ring"), ("simp", "linarith"),
    ("cases", "simp"), ("cases", "linarith"),
    ("constructor", "intro"), ("constructor", "simp")
]

def load_data(files):
    data = []
    print(f"Loading data from {files}...")
    for path in files:
        if not os.path.exists(path):
            print(f"Warning: {path} not found!")
            continue
        count = 0
        with open(path) as f:
            for line in f:
                if not line.strip(): continue
                try:
                    entry = json.loads(line)
                    # Ensure we have a label
                    if "label" not in entry: continue
                    data.append(entry)
                    count += 1
                except json.JSONDecodeError:
                    continue
        print(f"  Loaded {count} samples from {path}")
        
    return data

def extract_tactic_tokens(proof_str):
    """
    Simple tokenizer that extracts tactic names from a proof string.
    Matches the logic used in analyze_minif2f_vocab.
    """
    tokens = []
    # Replace semicolons with newlines for splitting
    steps = proof_str.replace(';', '\n').split('\n')
    for step in steps:
        step = step.strip()
        if not step: continue
        # Get first word
        first_word = step.split(' ')[0].split('[')[0].strip()
        if first_word:
            tokens.append(first_word)
    return tokens

def featurize(entry: Dict):
    # If tokenized_tactics exists (from old generation), use it
    # Otherwise, tokenize on the fly (for new MiniF2F data)
    tokens = entry.get("tokenized_tactics")
    if not tokens:
        tokens = extract_tactic_tokens(entry.get("proof", ""))
    
    # 1. Feature: Length
    num_steps = len(tokens)
    
    # 2. Feature: Terminal Tactic
    # Check if last tactic is a "finishing" tactic
    terminals = {"simp", "rfl", "assumption", "trivial", "linarith", "nlinarith", "ring", "norm_num", "decide"}
    ends_with_terminal = 1 if tokens and tokens[-1] in terminals else 0
    
    # 3. Feature: Bag of Tactics (Counts)
    counts = Counter(tokens)
    bot = [counts.get(tac, 0) for tac in VOCAB]
    
    # 4. Feature: Transitions (Bigrams)
    token_pairs = list(zip(tokens[:-1], tokens[1:]))
    bigrams = [token_pairs.count(p) for p in BIGRAM_PAIRS]
    
    # Combine all features
    # [Length, Terminal, ...Counts..., ...Bigrams...]
    features = [num_steps, ends_with_terminal] + bot + bigrams
    return features

def train_and_eval(train_data, test_data=None):
    # BALANCE TRAINING DATA
    valid_samples = [d for d in train_data if d["label"] == 1]
    invalid_samples = [d for d in train_data if d["label"] == 0]
    
    print(f"\nOriginal Train Balance: {len(valid_samples)} Valid, {len(invalid_samples)} Invalid")
    
    # Oversample Valid (10x) - Adjusted for Hybrid Dataset
    # Algebra usually has 1 valid : 34 invalid
    # MiniF2F has 1 valid : 50 invalid
    # 10x oversampling is a safe bet to boost recall
    balanced_train = train_data + (valid_samples * 10)
    random.shuffle(balanced_train)
    
    print(f"Balanced Train Size: {len(balanced_train)} (Oversampled Valid 10x)")

    print("Featurizing Training data...")
    X_train = [featurize(d) for d in balanced_train]
    y_train = [d["label"] for d in balanced_train]
    
    print(f"Feature vector size: {len(X_train[0])}")
    
    print("Training MLP Classifier...")
    # Increased max_iter and hidden layers for more complex data
    clf = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500, random_state=42)
    clf.fit(X_train, y_train)
    
    # Evaluate on Training Data (Sanity Check)
    train_preds = clf.predict(X_train)
    print("\n--- Training Set Performance ---")
    print(classification_report(y_train, train_preds, target_names=["Invalid", "Valid"]))
    
    if test_data:
        print("\nFeaturizing Test data...")
        X_test = [featurize(d) for d in test_data]
        y_test = [d["label"] for d in test_data]
        
        test_preds = clf.predict(X_test)
        print("\n--- Test Set Performance ---")
        print(classification_report(y_test, test_preds, target_names=["Invalid", "Valid"]))
        
        return clf, f1_score(y_test, test_preds)
    
    return clf, 0.0

def main():
    # File paths
    TRAIN_FILE = "train_hybrid_algebra_minif2f.jsonl"
    TEST_FILE = "test_minif2f_ood.jsonl"
    
    # Load Training Data
    train_set = load_data([TRAIN_FILE])
    test_set = load_data([TEST_FILE])
    
    if not train_set or not test_set:
        print("Data missing! Exiting.")
        return

    # Shuffle Train
    random.seed(42)
    random.shuffle(train_set)
    
    print(f"Train size: {len(train_set)}")
    print(f"Test size: {len(test_set)} (Held-out MiniF2F)")
    
    # Train
    model, f1 = train_and_eval(train_set, test_set)

if __name__ == "__main__":
    main()
