import json, random, glob, re
from prooffilter.fast_symbolic_filter import fast_symbolic_filter

# 1. Load 1000+ correct proofs from multiple JSON files
all_data = []
for file in ["data/mathlib_dataset_combined.json", "data/mathlib_dataset_final.json", "data/all_theorems_final.json", "data/algebra_dataset_clean.json"]:
    try:
        data = json.load(open(file))
        if isinstance(data, list): all_data.extend(data)
    except:
        pass

valid_samples = []
for d in all_data:
    stmt = d.get('stmt', '')
    gold = d.get('gold', [])
    if not stmt or not gold: continue
    tac = gold[0] if isinstance(gold, list) else gold
    if not tac: continue
    valid_samples.append((stmt, str(tac)))

# Deduplicate to ensure valid tests
unique_valid = list({(s, t) for s, t in valid_samples})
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
print("  LARGE SCALE HYBRID DATASET TEST (N > 1000)")
print("="*60)
print(f"Evaluating {len(unique_valid)} VALID tactics (Real Proof Steps)...")
print(f"Evaluating {len(invalid_samples)} INVALID tactics (Hallucinations & Mutations)...")

print("\n============================================================")
print("  TEST RESULTS")
print("============================================================")
print("VALID TACTICS (True Positives)")
print(f"  Total:    {len(unique_valid)}")
print(f"  Passed:   {valid_passed}  ({(valid_passed/len(unique_valid))*100:.1f}%)")
print(f"  Rejected: {len(unique_valid) - valid_passed}  ({((len(unique_valid) - valid_passed)/len(unique_valid))*100:.1f}%)  <-- False Negatives")

print("\nINVALID TACTICS (True Negatives) - Synthetically Corrupted")
print(f"  Total:    {len(invalid_samples)}")
print(f"  Rejected: {invalid_rejected}  ({(invalid_rejected/len(invalid_samples))*100:.1f}%)  <-- Blocked by 0ms Symbolic Filter")
print(f"  Passed:   {len(invalid_samples) - invalid_rejected}  ({((len(invalid_samples) - invalid_rejected)/len(invalid_samples))*100:.1f}%)  <-- Needs Neural Dual-Encoder")

print("\n  Rejection Breakdown by Synthetic Error Type:")
for t, total in total_by_type.items():
    rej = rejection_by_type.get(t, 0)
    print(f"    {t:<30} {rej}/{total} blocked ({(rej/total)*100:.0f}%)")

