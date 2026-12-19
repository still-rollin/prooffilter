"""Guard accuracy on Mathlib steps: acceptance of 1,500 valid (state, tactic)
pairs and rejection of 1,500 corrupted pairs.

Usage:  python -m evals.eval_fast_symbolic_large
"""
import json, random
from prooffilter.fast_symbolic_filter import fast_symbolic_filter

# Valid pairs: real per-step states (with a turnstile) from the Mathlib trace.
MASSIVE_FILE = "backend/raw/mathlib_massive_all.json"
valid_samples = []
for thm in json.load(open(MASSIVE_FILE)):
    for step in thm.get("proof_steps", []):
        stmt = step.get("state_before", "")
        tac = step.get("tactic", "")
        if stmt and tac and "⊢" in stmt:
            valid_samples.append((stmt, tac.strip()))

# Deduplicate to ensure valid tests
unique_valid = sorted({(s, t) for s, t in valid_samples})  # sorted: set order varies per process
random.seed(42)
random.shuffle(unique_valid)
unique_valid = unique_valid[:1500]  # Take up to 1500

print(f"Loaded {len(unique_valid)} Correct Proof Steps for testing.")

# 2. Advanced Garbage Generators
GARBAGE_TEMPLATES = [
    ("rw [h_nonexistent_99]",   "hallucination_rw"),
    ("apply fake_lemma_xyz",    "hallucination_apply"),
    ("exact h_gone",            "hallucination_exact"),
    ("simp [h_fake]",           "hallucination_simp"),
    ("left",                    "type_mismatch_or"),
    ("constructor",             "type_mismatch_constructor"),
    ("rw []",                   "syntax_empty_brackets"),
    ("simp ()",                 "syntax_empty_brackets"),
    ("rw h_fake at",            "syntax_trailing_at"),
    ("exact h$",                "syntax_invalid_ident"),
    ("rw (hx",                  "syntax_unbalanced"),
    ("exact " + "a " * 55,      "syntax_spam_length")
]

def generate_incorrect_tactic(stmt, gold_tac):
    # Strategy 1: Random hallucination from template
    if random.random() < 0.4:
        gtac, gtype = random.choice(GARBAGE_TEMPLATES)
        return gtac, gtype
        
    # Strategy 2: Mutate the gold tactic (Simulation of typical LLM typo)
    tokens = gold_tac.replace('[',' ').replace(']',' ').split()
    if not tokens: return "rw []", "syntax_empty_brackets"
    
    mutation_type = random.choice(["duplicate_token", "truncate_at", "insert_junk_math", "mutate_ident"])
    
    if mutation_type == "duplicate_token":
        idx = random.randint(0, len(tokens)-1)
        # Repeat a token
        tokens.insert(idx, tokens[idx])
        return " ".join(tokens), "mutation_duplicate_token"
        
    elif mutation_type == "truncate_at":
        if "at" in tokens:
            # Cut off everything after 'at'
            idx = tokens.index("at")
            return " ".join(tokens[:idx+1]), "mutation_trailing_at"
        else:
            return gold_tac + " at", "mutation_trailing_at"
            
    elif mutation_type == "insert_junk_math":
        idx = random.randint(0, len(tokens)-1)
        tokens[idx] += "@#"
        return " ".join(tokens), "mutation_junk_math"
        
    elif mutation_type == "mutate_ident":
        # Replace a valid variable with a purely hallucinated one
        if len(tokens) > 1:
            tokens[1] = "h_" + str(random.randint(100, 999))
            return " ".join(tokens), "mutation_hallucinated_ident"
            
    return "apply fake_lemma", "hallucination_apply"

invalid_samples = []
for stmt, gold in unique_valid:
    bad_tac, bad_type = generate_incorrect_tactic(stmt, gold)
    invalid_samples.append((stmt, bad_tac, bad_type))

# 3. Evaluate Target
valid_passed = 0
valid_failed = []

for stmt, tac in unique_valid:
    passed, reason = fast_symbolic_filter(stmt, tac)
    if passed: valid_passed += 1
    else: valid_failed.append((tac, reason))

invalid_rejected = 0
rejection_by_type = {}

for stmt, tac, gtype in invalid_samples:
    passed, reason = fast_symbolic_filter(stmt, tac)
    if not passed:
        invalid_rejected += 1
        rejection_by_type[gtype] = rejection_by_type.get(gtype, 0) + 1
    if gtype not in rejection_by_type and passed:
        rejection_by_type[gtype] = rejection_by_type.get(gtype, 0)

from collections import Counter
total_by_type = Counter([t for _,_, t in invalid_samples])

print("\n" + "="*60)
print("  GUARD EVALUATION")
print("="*60)
print(f"Evaluating {len(unique_valid)} VALID tactics (Real Proof Steps)...")
print(f"Evaluating {len(invalid_samples)} INVALID tactics (Hallucinations & Mutations)...")

print("\n============================================================")
print("  TEST RESULTS")
print("============================================================")
print("VALID TACTICS (True Positives)")
print(f"  Total:    {len(unique_valid)}")
print(f"  Passed:   {valid_passed}  ({(valid_passed/len(unique_valid))*100:.1f}%)")
print(f"  Rejected: {len(unique_valid) - valid_passed}  ({((len(unique_valid) - valid_passed)/len(unique_valid))*100:.1f}%)  <-- false rejections")

print("\nINVALID TACTICS (True Negatives) - Synthetically Corrupted")
print(f"  Total:    {len(invalid_samples)}")
print(f"  Rejected: {invalid_rejected}  ({(invalid_rejected/len(invalid_samples))*100:.1f}%)  <-- blocked by the guard")
print(f"  Passed:   {len(invalid_samples) - invalid_rejected}  ({((len(invalid_samples) - invalid_rejected)/len(invalid_samples))*100:.1f}%)  <-- left to the scorer")

print("\n  Rejection Breakdown by Synthetic Error Type:")
for t, total in total_by_type.items():
    rej = rejection_by_type.get(t, 0)
    print(f"    {t:<30} {rej}/{total} blocked ({(rej/total)*100:.0f}%)")

