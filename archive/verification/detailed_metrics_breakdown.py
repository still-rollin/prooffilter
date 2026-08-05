import json
import numpy as np
import joblib
from collections import Counter
import math
from verification.re_eval_core import featurize, load_data

MODEL_PATH = "gatekeeper_model_expanded.pkl"
DATA_CLEAN_PATH = "dataset_mutation_expanded_clean.jsonl"

def calculate_entropy(counts):
    total = sum(counts.values())
    if total == 0: return 0
    probs = [c/total for c in counts.values()]
    return -sum(p * math.log2(p) for p in probs if p > 0)

def main():
    print("Loading model and data...")
    model = joblib.load(MODEL_PATH)
    data = load_data(DATA_CLEAN_PATH)
    
    # 1. Metric Breakdown by Tactic Family & Complexity
    families = ["rw", "apply", "simp", "cases", "intro", "constructor"]
    complexity_bins = [(0, 5), (6, 15), (16, 30), (31, 100)]
    
    results = {}
    
    X = np.array([featurize(e) for e in data])
    probs = model.predict_proba(X)[:, 1]
    preds = (probs > 0.5).astype(int)
    labels = np.array([e["label"] for e in data])
    
    print("\n--- PERFORMANCE BY TACTIC FAMILY ---")
    print(f"{'Family':<12} | {'Count':<6} | {'Acc':<6} | {'Prec':<6} | {'Rec':<6}")
    for fam in families:
        idx = []
        for i, e in enumerate(data):
            tacs = e.get("raw_tactics", [])
            if tacs and tacs[0].startswith(fam):
                idx.append(i)
        if not idx: continue
        f_labels = labels[idx]
        f_preds = preds[idx]
        acc = np.mean(f_labels == f_preds)
        tp = np.sum((f_labels == 1) & (f_preds == 1))
        pp = np.sum(f_preds == 1)
        lp = np.sum(f_labels == 1)
        prec = tp / pp if pp > 0 else 0
        rec = tp / lp if lp > 0 else 0
        print(f"{fam:<12} | {len(idx):<6} | {acc:.3f} | {prec:.3f} | {rec:.3f}")

    print("\n--- PERFORMANCE BY GOAL COMPLEXITY (# Hypotheses) ---")
    print(f"{'Hyp Range':<12} | {'Count':<6} | {'Acc':<6} | {'Prec':<6}")
    for low, high in complexity_bins:
        idx = [i for i, e in enumerate(data) if low <= e.get('theorem_statement', '').count(':') <= high]
        if not idx: continue
        h_labels = labels[idx]
        h_preds = preds[idx]
        acc = np.mean(h_labels == h_preds)
        tp = np.sum((h_labels == 1) & (h_preds == 1))
        pp = np.sum(h_preds == 1)
        prec = tp / pp if pp > 0 else 0
        print(f"{low:>2}-{high:<8} | {len(idx):<6} | {acc:.3f} | {prec:.3f}")

    # 2. Information Theoretic Rigor
    tactic_list = []
    for e in data:
        if e["label"] == 1:
            tacs = e.get("raw_tactics", [])
            if tacs: tactic_list.append(tacs[0])
    h_t = calculate_entropy(Counter(tactic_list))
    
    # H(T|G)
    goal_heads = [e.get("theorem_name", "unk")[:5] for e in data if e["label"] == 1] # Proxy for G
    joint_tg = Counter(zip(goal_heads, tactic_list))
    g_counts = Counter(goal_heads)
    h_t_g = 0
    for g, count in g_counts.items():
        cond_t = {t: joint_tg[(g, t)] for _, t in joint_tg if _ == g}
        h_t_g += (count / sum(g_counts.values())) * calculate_entropy(cond_t)
        
    print(f"\n--- INFORMATION RIGOR ---")
    print(f"H(T)   : {h_t:.4f} bits")
    print(f"H(T|G) : {h_t_g:.4f} bits (Goal Only)")
    print(f"Gain   : {(1 - h_t_g/h_t)*100:.2f}% (Reduction in logical uncertainty)")
    
if __name__ == "__main__":
    main()
