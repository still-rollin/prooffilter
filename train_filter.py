import json
import random
import numpy as np
import os
from collections import Counter
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report
from typing import List, Dict

# --- CONFIGURATION ---
NUM_TRAIN_THEOREMS = 32
VOCAB = ["intro", "intros", "simp", "assumption", "cases", "constructor", "repeat", "rfl", "rw", "specialize", "apply", "left", "right", "trivial", "induction"]
BIGRAM_PAIRS = [
    ("intro", "simp"), ("intro", "constructor"), ("intro", "cases"),
    ("cases", "simp"), ("cases", "constructor"), ("cases", "assumption"),
    ("constructor", "intro"), ("constructor", "assumption"), ("constructor", "simp"),
    ("rw", "rw"), ("rw", "simp"), ("simp", "simp"),
    ("repeat", "constructor"), ("repeat", "cases"), ("specialize", "cases")
]

def load_data(path):
    data = []
    if not os.path.exists(path): return []
    with open(path) as f:
        for line in f:
            data.append(json.loads(line))
    return data

def featurize(entry: Dict, mode="all"):
    tokens = entry.get("tokenized_tactics", [])
    raw_tacs = entry.get("raw_tactics", [])
    num_steps = len(tokens)
    
    # 0. Terminal-only
    ends_with_terminal = 1 if tokens and tokens[-1] in ["simp", "rfl", "assumption", "trivial"] else 0
    if mode == "terminal": return [ends_with_terminal]

    # 1. Length Features
    length_feats = [num_steps, sum(len(t) for t in raw_tacs)]
    if mode == "length": return length_feats

    # 2. Bag of Tactics (Counts)
    counts = Counter(tokens)
    bot = [counts.get(tac, 0) for tac in VOCAB]
    if mode == "counts": return bot  # Pure unigrams as requested

    # 3. Transitions (Bigrams)
    token_pairs = list(zip(tokens[:-1], tokens[1:]))
    bigrams = [token_pairs.count(p) for p in BIGRAM_PAIRS]
    if mode == "transitions": return bot + bigrams

    # 4. UNK + Positional (Full)
    unk_ratio = counts.get("UNK", 0) / num_steps if num_steps > 0 else 0
    unk_early = 1 if "UNK" in tokens[:2] else 0
    starts_with_intro = 1 if tokens and tokens[0] in ["intro", "intros"] else 0
    
    full = length_feats + bot + bigrams + [unk_ratio, unk_early, starts_with_intro, ends_with_terminal]
    return full

def get_metrics_at_retention(probs, entries, k):
    thm_to_attempts = {}
    for i, entry in enumerate(entries):
        n = entry["theorem_name"]
        if n not in thm_to_attempts: thm_to_attempts[n] = []
        thm_to_attempts[n].append({"score": probs[i], "label": entry["label"]})
    
    total_valid = sum(1 for e in entries if e["label"] == 1)
    preserved_v = 0
    survivals = 0
    
    for thm, atts in thm_to_attempts.items():
        sorted_atts = sorted(atts, key=lambda x: x["score"], reverse=True)
        num_keep = max(1, int(len(atts) * k))
        kept = sorted_atts[:num_keep]
        preserved_v += sum(1 for a in kept if a["label"] == 1)
        if any(a["label"] == 1 for a in kept): survivals += 1
        
    recall = preserved_v / total_valid if total_valid > 0 else 0
    survival_rate = survivals / len(thm_to_attempts) if thm_to_attempts else 0
    return recall, survival_rate

def run_experiment(train_entries, test_entries_iid, test_entries_ood, mode="all", seed=42):
    X_train = np.array([featurize(e, mode) for e in train_entries])
    y_train = np.array([e["label"] for e in train_entries])
    
    model = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=1000, random_state=seed)
    model.fit(X_train, y_train)
    
    # Eval IID
    X_iid = np.array([featurize(e, mode) for e in test_entries_iid])
    probs_iid = model.predict_proba(X_iid)[:, 1]
    rec_30_iid, sur_30_iid = get_metrics_at_retention(probs_iid, test_entries_iid, 0.3)
    
    # Eval OOD
    X_ood = np.array([featurize(e, mode) for e in test_entries_ood])
    probs_ood = model.predict_proba(X_ood)[:, 1]
    rec_30_ood, sur_30_ood = get_metrics_at_retention(probs_ood, test_entries_ood, 0.3)
    
    return {
        "iid_recall_30": rec_30_iid,
        "iid_survival_30": sur_30_iid,
        "ood_recall_30": rec_30_ood,
        "ood_survival_30": sur_30_ood,
        "probs_iid": probs_iid
    }

def main():
    data_short = load_data("dataset_mutation.jsonl")
    data_long = load_data("dataset_mutation_long.jsonl")
    
    all_thms = sorted(list(set(e["theorem_name"] for e in data_short)))
    random.seed(42)
    random.shuffle(all_thms)
    train_thms = set(all_thms[:NUM_TRAIN_THEOREMS])
    test_thms = set(all_thms[NUM_TRAIN_THEOREMS:])
    
    train_entries = [e for e in data_short if e["theorem_name"] in train_thms]
    test_iid = [e for e in data_short if e["theorem_name"] in test_thms]
    test_ood = data_long

    # 1. Ablation Study
    print("--- Ablation Study (Recall @ 30%) ---")
    print(f"{'Feature Set':<15} | {'IID Recall':<10} | {'IID Survival':<12} | {'OOD Survival'}")
    print("-" * 65)
    
    # Random Baseline calculation
    random.seed(42)
    total_v = sum(1 for e in test_iid if e["label"] == 1)
    ood_v = sum(1 for e in test_ood if e["label"] == 1)
    thm_to_atts = {}
    for e in test_iid:
        if e["theorem_name"] not in thm_to_atts: thm_to_atts[e["theorem_name"]] = []
        thm_to_atts[e["theorem_name"]].append(e["label"])
    
    def get_random_metrics(entries, k):
        t_to_a = {}
        for e in entries:
            name = e["theorem_name"]
            if name not in t_to_a: t_to_a[name] = []
            t_to_a[name].append(e["label"])
        
        sim_v, sim_s = 0, 0
        for labels in t_to_a.values():
            kept = random.sample(labels, max(1, int(len(labels) * k)))
            sim_v += sum(kept)
            if any(l == 1 for l in kept): sim_s += 1
        return sim_v, sim_s / len(t_to_a)

    rv, rs = get_random_metrics(test_iid, 0.3)
    ov, os = get_random_metrics(test_ood, 0.3)
    print(f"{'Random':<15} | {rv/total_v:>10.2f} | {rs*100:>11.1f}% | {os*100:>11.1f}%")

    for mode in ["terminal", "length", "counts", "transitions", "all"]:
        res = run_experiment(train_entries, test_iid, test_ood, mode=mode)
        print(f"{mode:<15} | {res['iid_recall_30']:>10.2f} | {res['iid_survival_30']*100:>12.1f}% | {res['ood_survival_30']*100:>11.1f}%")

    # 2. Seed Stability (Full Model)
    print("\n--- Seed Stability (N=3) ---")
    seeds = [42, 123, 999]
    s_iid = []
    s_ood = []
    for s in seeds:
        res = run_experiment(train_entries, test_iid, test_ood, mode="all", seed=s)
        s_iid.append(res['iid_survival_30'])
        s_ood.append(res['ood_survival_30'])
    print(f"IID Survival @ 30%: {np.mean(s_iid)*100:.1f}% ± {np.std(s_iid)*100:.1f}%")
    print(f"OOD Survival @ 30%: {np.mean(s_ood)*100:.1f}% ± {np.std(s_ood)*100:.1f}%")

    # 3. Safety Frontier (Best Model)
    print("\n--- Safety-Efficiency Frontier (IID) ---")
    best_res = run_experiment(train_entries, test_iid, test_ood, mode="all")
    print(f"{'Retention %':<15} | {'Survival %':<12} | {'Recall':<8} | {'Rand. Sur.'}")
    for k in [0.1, 0.2, 0.3, 0.4, 0.5]:
        rec, sur = get_metrics_at_retention(best_res['probs_iid'], test_iid, k)
        # Average random survival over 100 trials
        rs_avg = np.mean([get_random_metrics(test_iid, k)[1] for _ in range(100)])
        print(f"{k*100:>10.0f}%        | {sur*100:>11.1f}% | {rec:>8.2f} | {rs_avg*100:>10.1f}%")

    # 4. Calibration Check
    print("\n--- Calibration (Predicted Prob vs Actual Success) ---")
    probs = best_res['probs_iid']
    labels = np.array([e["label"] for e in test_iid])
    bins = np.linspace(0, 1, 6)
    for i in range(len(bins)-1):
        idx = (probs >= bins[i]) & (probs < bins[i+1])
        if np.any(idx):
            print(f"Bin {bins[i]:.1f}-{bins[i+1]:.1f}: Mean Prob={np.mean(probs[idx]):.2f}, Actual Success={np.mean(labels[idx]):.2f}")

    # 5. Failure Mode Taxonomy Dump
    print("\n--- Failure Mode Taxonomy Dump (Top-30% retention miss) ---")
    failures = []
    # Use best model entries
    probs = best_res['probs_iid']
    thm_to_attempts = {}
    for i, entry in enumerate(test_iid):
        n = entry["theorem_name"]
        if n not in thm_to_attempts: thm_to_attempts[n] = []
        thm_to_attempts[n].append({"score": probs[i], "label": entry["label"], "entry": entry})
    
    for thm, atts in thm_to_attempts.items():
        sorted_atts = sorted(atts, key=lambda x: x["score"], reverse=True)
        num_keep = max(1, int(len(atts) * 0.3))
        kept = sorted_atts[:num_keep]
        
        # 1. False Negatives (Valid but missed)
        missed_valid = [a for a in sorted_atts[num_keep:] if a["label"] == 1]
        for mv in missed_valid[:2]:
            failures.append({
                "thm": thm, "score": float(mv["score"]), 
                "tactics": mv["entry"]["raw_tactics"],
                "type": "False Negative (Valid but ranked low)",
                "reason": mv["entry"].get("reason", "unknown")
            })
            
        # 2. False Positives (Invalid but ranked high)
        bad_high = [a for a in kept if a["label"] == 0]
        for bh in bad_high[:2]:
            failures.append({
                "thm": thm, "score": float(bh["score"]),
                "tactics": bh["entry"]["raw_tactics"],
                "type": "False Positive (Invalid but ranked high)",
                "reason": bh["entry"].get("reason", "unknown")
            })
    
    with open("failures_taxonomy.json", "w") as f:
        json.dump(failures, f, indent=2)
    print(f"Dumped {len(failures)} failures/anomalies to failures_taxonomy.json")

if __name__ == "__main__":
    main()
