import json
import random
from collections import Counter, defaultdict
import math
import re

DATA_FILE = "mathlib_massive_all.json"
SAMPLE_SIZE = 10000

def get_goal_head(state):
    # Heuristic to find the 'head' symbol of the goal
    if '\u22a2' in state:
        goal_part = state.split('\u22a2')[1].strip()
    else:
        goal_part = state.strip()
        
    # Standard Lean Symbols
    if '\u2200' in goal_part: return "FORALL"
    if '\u2192' in goal_part or '->' in goal_part: return "IMPLIES"
    if '\u2227' in goal_part: return "AND"
    if '\u2228' in goal_part: return "OR"
    if '\u2194' in goal_part: return "IFF"
    if '=' in goal_part: return "EQ"
    if '\u2264' in goal_part or '\u2265' in goal_part: return "INEQ"
    if '<' in goal_part or '>' in goal_part: return "STRICT_INEQ"
    if '\u2203' in goal_part: return "EXISTS"
    
    # Catch-all
    return "OTHER"

def get_tactic_type(tactic):
    return tactic.split()[0] if tactic else "NONE"

def compute_entropy(labels):
    counts = Counter(labels)
    total = sum(counts.values())
    probs = [c/total for c in counts.values()]
    return -sum(p * math.log2(p) for p in probs)

def analyze_structure():
    print(f"Loading {SAMPLE_SIZE} samples...")
    try:
        with open(DATA_FILE, 'r') as f:
            raw = json.load(f)
            random.shuffle(raw)
    except: return

    data = []
    count = 0 
    for thm in raw:
        for step in thm['proof_steps']:
            state = step['state_before']
            tac = step['tactic']
            if len(tac) < 2: continue
            
            head = get_goal_head(state)
            ttype = get_tactic_type(tac)
            
            data.append({"head": head, "tactic": ttype})
            count += 1
            if count >= SAMPLE_SIZE: break
        if count >= SAMPLE_SIZE: break

    print(f"Analyzed {len(data)} steps.")
    
    # Joint Distribution P(Tactic | Head)
    joint = defaultdict(list)
    for d in data:
        joint[d["head"]].append(d["tactic"])
        
    print("\n[Experiment 1] Tactic-Goal Mutual Information")
    avg_entropy = 0
    total_w = 0
    
    for head, tactics in joint.items():
        if len(tactics) < 50: continue # Skip rare heads
        
        counts = Counter(tactics)
        top3 = counts.most_common(3)
        total = len(tactics)
        entropy = compute_entropy(tactics)
        
        print(f"\nGoal Head: {head} (N={total})")
        print(f"  Entropy: {entropy:.2f} bits")
        print(f"  Top Tactics: {top3}")
        
        # Weighted avg
        avg_entropy += entropy * total
        total_w += total
        
    print(f"\nWeighted Average Conditional Entropy H(Tactic|Goal): {avg_entropy/total_w:.2f} bits")
    
    # Baseline Entropy (Unconditional)
    all_tactics = [d["tactic"] for d in data]
    base_entropy = compute_entropy(all_tactics)
    print(f"Baseline Entropy H(Tactic): {base_entropy:.2f} bits")
    
    ig = base_entropy - (avg_entropy/total_w)
    print(f"Information Gain (Predictive Power of Goal Head): {ig:.2f} bits")
    print(f"Relative Gain: {ig/base_entropy*100:.1f}%")
    
    # Interpretation
    if ig/base_entropy > 0.4:
        print(">> CONCLUSION: Goal Structure is HIGHLY PREDICTIVE. Shallow Model works.")
    elif ig/base_entropy > 0.1:
        print(">> CONCLUSION: Goal Structure is MODERATELY PREDICTIVE. Deep Model needed.")
    else:
        print(">> CONCLUSION: Goal Structure is WEAK. Reasoning required.")

if __name__ == "__main__":
    analyze_structure()
