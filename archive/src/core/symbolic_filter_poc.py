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

def get_goal_target(state_str):
    """
    Finds the line after the turnstile.
    Supports various notations: \u22a2, |-, |--
    """
    for ts in ['\u22a2', '|--', '|-']:
        if ts in state_str:
            return state_str.split(ts)[1].strip()
    return state_str # Fallback to whole string if no turnstile found

def symbolic_filter(state, tactic):
    """
    Returns (Keep: bool, Reason: str)
    """
    tokens = tactic.replace('[', ' ').replace(']', ' ').replace(',', ' ').replace(';', ' ').split()
    if not tokens: return True, "Empty"
    
    first_word = tokens[0]
    target = get_goal_target(state)
    
    # 1. GRAMMAR CHECK (Hard Failures)
    if first_word in ["rw", "rewrite", "exact", "apply"] and len(tokens) == 1:
        return False, f"Missing Args ({first_word})"
    
    # Note: simp and aesop are fine with 0 args
    
    # 2. TARGET MISMATCH (Logical Failures)
    if first_word in ["intro", "intros", "rintro"]:
        #intro only works for forall/implies
        is_pi = any(x in target.lower() for x in ["\u2200", "\u2192", "->", "\u03a0", "forall", "∀"])
        if not is_pi:
            return False, "Target Mismatch (Intro on non-Pi)"

    if first_word == "constructor":
        # constructor works for And, Exists, Iff, or Inductives with 1 constructor.
        # Simple check: If target is Equality, constructor usually works (for rfl).
        # If Target is Or, it's risky (should use left/right).
        if "\u2228" in target: # Or
            return False, "Target Mismatch (Constructor on Or - use left/right)"

    # 3. CONTEXT CHECK (Hallucinations)
    safe_keywords = ["intro", "intros", "exact", "refine", "apply", "have", "let", "cases", "rcases", "induction", "constructor", "split", "by", "calc", "\u00b7", "wlog", "suffices", "obtain"]
    
    needs_context = ["rw", "rewrite", "simp", "simp_all", "clear", "revert", "specialize"]
    
    is_context_sensitive = first_word in needs_context
            
    if not is_context_sensitive:
        return True, "Safe/Logic Check Pass"
        
    context = get_local_context(state)
    
    for t in tokens[1:]:
        # Hallucination Check
        is_hyp_pattern = (t.startswith('h') and any(c.isdigit() for c in t)) or (t in ['h', 'hp', 'hq', 'hr', 'hx', 'hy'])
        
        if is_hyp_pattern:
             if t not in context:
                 return False, f"Missing Hyp ({t})"
                 
        if first_word == "clear":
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
            
            # Target Mismatch Test
            if "\u2200" not in state and "\u2192" not in state:
                data.append({"state": state, "tactic": "intro h", "label": 0, "type": "Mismatch_Intro"})
            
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
