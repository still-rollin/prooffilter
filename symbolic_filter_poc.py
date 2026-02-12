import json
import re
import random
from collections import defaultdict

# --- INSANELY SAFE SYMBOLIC RULES ---

def get_local_context(state_str):
    """
    Parses the state string to find available hypothesis names.
    """
    context = set()
    lines = state_str.split('\n')
    for line in lines:
        if '\u22a2' in line: break 
        parts = line.split(':')
        if len(parts) > 1:
            names = parts[0].strip().split()
            for n in names:
                clean_n = n.strip('()[]{}')
                if clean_n and clean_n[0].islower(): 
                    context.add(clean_n)
    return context

def symbolic_filter(state, tactic):
    """
    Returns (Keep: bool, Reason: str)
    """
    
    # 1. WHITELIST (Flexible Tactics)
    safe_keywords = ["intro", "intros", "exact", "refine", "apply", "have", "let", "cases", "rcases", "induction", "constructor", "split", "by", "calc", "\u00b7", "wlog", "suffices", "obtain"]
    
    msg = "Pass"
    first_word = tactic.split()[0] if tactic.split() else ""
    if first_word in safe_keywords:
        return True, "Safe Keyword"
    
    # 2. DETERMINISTIC CHECK (Missing Context)
    needs_context = ["rw", "rewrite", "simp", "simp_all", "clear", "revert", "specialize"]
    
    is_context_sensitive = False
    for kw in needs_context:
        if kw in tactic.split(): 
            is_context_sensitive = True
            break
            
    if not is_context_sensitive:
        return True, "Unknown/Safe"
        
    # Extract identifiers
    tokens = tactic.replace('[', ' ').replace(']', ' ').replace(',', ' ').replace(';', ' ').split()
    context = get_local_context(state)
    
    for t in tokens:
        # Check potential local var reference
        # Heuristic: Starts with 'h', contains numbers, short (< 5 chars), no dots.
        # OR: explicit variable names like 'h', 'hp', 'hq', 'hr', 'x', 'y', 'n'
        
        # Be careful: 'x', 'y' might be bound variables not in context but valid in tactic scope?
        # Actually in Lean, tactics usually refer to context vars.
        
        is_hyp_pattern = (t.startswith('h') and any(c.isdigit() for c in t)) or (t in ['h', 'hp', 'hq', 'hr'])
        
        if is_hyp_pattern:
             if t not in context:
                 return False, f"Missing Hyp ({t})"
                 
        if first_word == "clear" and t != "clear":
            if t not in context:
                 return False, f"Clear Missing ({t})"

    return True, "Context Valid"

# --- EXPERIMENT ---
def run_symbolic_analysis():
    print("Loading 10,000 samples for DEEP Symbolic Analysis...")
    data = []
    try:
        with open("mathlib_massive_all.json", "r", encoding='utf-8') as f:
            raw = json.load(f)
            random.shuffle(raw)
    except: return

    # Generate huge dataset
    for thm in raw[:2000]: # Scan 2000 theorems -> ~10-20k steps
        for step in thm['proof_steps']:
            state = step['state_before']
            tac = step['tactic']
            
            # Valid Pair
            data.append({"state": state, "tactic": tac, "label": 1, "type": "Valid"})
            
            # Invalid Pairs (Specific Hallucinations)
            if "h99" not in state:
                data.append({"state": state, "tactic": "rw [h99]", "label": 0, "type": "Hallucination_RW"})
            
            if "h_fake" not in state:
                 data.append({"state": state, "tactic": "simp [h_fake]", "label": 0, "type": "Hallucination_Simp"})
                 
            if "h_gone" not in state:
                 data.append({"state": state, "tactic": "clear h_gone", "label": 0, "type": "Hallucination_Clear"})
            
            if len(data) > 10000: break
        if len(data) > 10000: break
    
    print(f"Total Samples: {len(data)}")
    
    # Stats
    stats = defaultdict(lambda: {"total": 0, "kept": 0, "killed": 0})
    
    for d in data:
        keep, reason = symbolic_filter(d["state"], d["tactic"])
        type_key = d["type"]
        
        stats[type_key]["total"] += 1
        if keep: stats[type_key]["kept"] += 1
        else: stats[type_key]["killed"] += 1
        
        # Log False Negatives
        if d["label"] == 1 and not keep:
            # print(f"FN ({reason}): {d['tactic']}")
            pass
            
    # Report
    print(f"\n{'Type':<20} | {'Total':<8} | {'Kept':<8} | {'Killed':<8} | {'Rate':<8}")
    print("-" * 65)
    for k, v in stats.items():
        rate = v["killed"]/v["total"] * 100 if v["total"] > 0 else 0
        if "Valid" in k:
             # For Valid, we want Killed to be low
             print(f"{k:<20} | {v['total']:<8} | {v['kept']:<8} | {v['killed']:<8} | {rate:.2f}% (Error)")
        else:
             # For Invalid, we want Killed to be high
             print(f"{k:<20} | {v['total']:<8} | {v['kept']:<8} | {v['killed']:<8} | {rate:.2f}% (Success)")

    # Overall Safety
    valid_stats = stats["Valid"]
    safety = valid_stats["kept"] / valid_stats["total"] * 100
    print(f"\nOVERALL SAFETY (Valid Retention): {safety:.2f}%")

if __name__ == "__main__":
    run_symbolic_analysis()
