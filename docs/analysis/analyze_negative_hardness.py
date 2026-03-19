import json
import random
from collections import Counter, defaultdict

DATA_FILE = "mathlib_massive_all.json"

# Semantic Clusters (Manual)
CLUSTERS = {
    "Rewriting": ["rw", "rewrite", "simp", "simp_all", "dsimp", "rwa", "simpa", "erewrite", "trans", "calc"],
    "Logic": ["intro", "intros", "exact", "assumption", "trivial", "exfalso", "contradiction", "by_contra", "push_neg"],
    "Structure": ["cases", "rcases", "induction", "split", "constructor", "left", "right", "exists", "use", "obtain"],
    "Arithmetic": ["linarith", "nlinarith", "ring", "ring_nf", "norm_num", "field_simp", "polyrith", "linear_combination", "gcongr", "positivity"],
    "Forward": ["have", "let", "specialize", "so", "suffices"],
    "Backward": ["apply", "refine", "convert"],
    "Meta": ["by", "all_goals", "repeat", "any_goals", "try"],
}

TACTIC_TO_CLUSTER = {}
for name, tactics in CLUSTERS.items():
    for t in tactics:
        TACTIC_TO_CLUSTER[t] = name

def get_cluster(tactic):
    head = tactic.split()[0] if tactic else ""
    return TACTIC_TO_CLUSTER.get(head, "Other")

def analyze_negatives():
    print("Analyzing 5000 random negative samples...")
    try:
        with open(DATA_FILE, 'r') as f:
            raw = json.load(f)
            random.shuffle(raw)
    except: return

    stats = {
        "Same_Cluster": 0,
        "Compatible_Cluster": 0, # e.g. Rewriting <-> Arithmetic
        "Different_Cluster": 0,
        "Total": 0
    }
    
    # Pre-defined valid replacement list used in training script logic
    common_tactics = ["simp", "rw", "apply", "exact", "intro", "cases", "linarith", "ring", "norm_num", "have", "let", "refine"]
    
    for thm in raw:
        for step in thm['proof_steps']:
            tactic = step['tactic']
            if len(tactic) < 3: continue
            
            # Simulate Corruption (Keyword Swap)
            bad_tac = tactic
            if random.random() < 0.5:
                tokens = tactic.split()
                if tokens:
                    tokens[0] = random.choice(common_tactics)
                    bad_tac = " ".join(tokens)
            else:
                tokens = tactic.split()
                if len(tokens) > 2:
                    random.shuffle(tokens)
                    bad_tac = " ".join(tokens)
                    
            if bad_tac == tactic: continue
            
            # Metric: Cluster similarity
            c1 = get_cluster(tactic)
            c2 = get_cluster(bad_tac)
            
            stats["Total"] += 1
            if c1 == c2 and c1 != "Other":
                stats["Same_Cluster"] += 1
            elif (c1 == "Rewriting" and c2 == "Arithmetic") or (c1 == "Arithmetic" and c2 == "Rewriting"):
                 stats["Compatible_Cluster"] += 1
            else:
                stats["Different_Cluster"] += 1
                
            if stats["Total"] >= 5000: break
        if stats["Total"] >= 5000: break
        
    print("\n[Experiment 3] Synthetic Negative Hardness")
    total = stats["Total"]
    same = stats["Same_Cluster"]
    comp = stats["Compatible_Cluster"]
    diff = stats["Different_Cluster"]
    
    print(f"Total Negatives: {total}")
    print(f"Same Cluster (Risky): {same} ({same/total*100:.1f}%)")
    print(f"Compatible (Ambiguous): {comp} ({comp/total*100:.1f}%)")
    print(f"Different Cluster (Good/Hard): {diff} ({diff/total*100:.1f}%)")
    
    risk = (same + comp) / total
    print(f"\nRisk Score (Potential False Negatives): {risk*100:.1f}%")
    
    if risk > 0.4:
        print(">> WARNING: Negatives might be too subtle/noisy. Consider enforcing cross-cluster swaps.")
    elif risk > 0.2:
        print(">> OK: Some noise, but manageable.")
    else:
        print(">> EXCELLENT: Negatives are distinct and clean.")

if __name__ == "__main__":
    analyze_negatives()
