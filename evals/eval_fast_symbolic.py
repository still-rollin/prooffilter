import json
import random
from collections import defaultdict
from prooffilter.fast_symbolic_filter import fast_symbolic_filter

print("=" * 60)
print("  FAST SYMBOLIC FILTER — REAL DATASET TEST")
print("=" * 60)

# Load real Mathlib data
with open("data/mathlib_dataset_combined.json") as f:
    data = json.load(f)

print(f"Loaded {len(data)} theorems from mathlib.\n")

# Prepare test cases
valid_samples = []
invalid_samples = []

GARBAGE = [
    ("rw [h_nonexistent_99]",   "hallucination_rw"),
    ("apply fake_lemma_xyz",    "hallucination_apply"),
    ("exact h_gone",            "hallucination_exact"),
    ("simp [h_fake]",           "hallucination_simp"),
    ("left",                    "type_mismatch_or"),
    ("constructor",             "type_mismatch_constructor"),
    ("intro h",                 "type_mismatch_intro"),
    ("rw [x]",                  "type_mismatch_rw"),    
    ("apply x",                 "type_mismatch_apply"), 
    # New Syntactic Formatting Garbage (LLM Decoding Errors)
    ("rw []",                   "syntax_empty_brackets"),
    ("simp ()",                 "syntax_empty_brackets"),
    ("rw h_fake at",            "syntax_trailing_at"),
    ("apply apply lemma",       "syntax_duplicate_token"),
    ("exact h$",                "syntax_invalid_ident"),
    ("rw (hx",                  "syntax_unbalanced"),
    ("exact " + "a " * 55,      "syntax_spam_length")
]

random.seed(42)

for thm in data[:1000]:
    stmt = thm.get('stmt', '')
    gold = thm.get('gold', [])
    if not gold or not stmt: continue
    
    # 1 Valid tactic (the actual mathlib proof step)
    tac = gold[0] if isinstance(gold, list) else gold
    if not tac: continue
    valid_samples.append((stmt, tac))
    
    # Generate 1 random garbage tactic per theorem
    garbage_tac, garbage_type = random.choice(GARBAGE)
    
    # For 'rw [x]' and 'apply x', try to find a real variable in the statement to make the test harder
    if "[x]" in garbage_tac or " x" in garbage_tac:
        # Extract a real variable from context if possible
        parts = stmt.split('⊢')
        if len(parts) > 1:
            local_ctx = parts[0]
            vars_found = []
            for line in local_ctx.split('\n'):
                if ':' in line:
                    v = line.split(':')[0].split()[0].strip('()[]{},')
                    if v and v[0].islower():
                        vars_found.append(v)
            if vars_found:
                chosen = random.choice(vars_found)
                garbage_tac = garbage_tac.replace("x", chosen)
                
    invalid_samples.append((stmt, garbage_tac, garbage_type))


# --- RUN TEST ---
stats = {
    "valid": {"total": 0, "pass": 0, "fail": 0, "fail_reasons": defaultdict(int)},
    "invalid": {"total": 0, "pass": 0, "fail": 0, "fail_types": defaultdict(int), "pass_types": defaultdict(int)}
}

print(f"Evaluating {len(valid_samples)} VALID tactics (Real Proof Steps)...")
for stmt, tac in valid_samples:
    passed, reason = fast_symbolic_filter(stmt, tac)
    stats["valid"]["total"] += 1
    if passed:
        stats["valid"]["pass"] += 1
    else:
        stats["valid"]["fail"] += 1
        stats["valid"]["fail_reasons"][reason.split(':')[0]] += 1

print(f"Evaluating {len(invalid_samples)} INVALID tactics (Hallucinations & Type Mismatches)...")
for stmt, gtac, gtype in invalid_samples:
    passed, reason = fast_symbolic_filter(stmt, gtac)
    stats["invalid"]["total"] += 1
    if not passed:
        stats["invalid"]["fail"] += 1
        stats["invalid"]["fail_types"][gtype] += 1
    else:
        stats["invalid"]["pass"] += 1
        stats["invalid"]["pass_types"][gtype] += 1


# --- REPORT ---
print("\n" + "=" * 60)
print("  TEST RESULTS")
print("=" * 60)

v_total = stats["valid"]["total"]
v_pass = stats["valid"]["pass"]
v_fail = stats["valid"]["fail"]

print(f"VALID TACTICS (True Positives)")
print(f"  Total:    {v_total}")
print(f"  Passed:   {v_pass}  ({v_pass/v_total*100:.1f}%)  <-- We want this to be 100%")
print(f"  Rejected: {v_fail}  ({v_fail/v_total*100:.1f}%)  <-- False Negatives")
if v_fail > 0:
    print("  Reasons for False Rejection:")
    for r, c in stats["valid"]["fail_reasons"].items():
        print(f"    - {r}: {c} cases")

i_total = stats["invalid"]["total"]
i_fail = stats["invalid"]["fail"]
i_pass = stats["invalid"]["pass"]

print(f"\nINVALID TACTICS (True Negatives)")
print(f"  Total:    {i_total}")
print(f"  Rejected: {i_fail}  ({i_fail/i_total*100:.1f}%)  <-- We want this to be HIGH")
print(f"  Passed:   {i_pass}  ({i_pass/i_total*100:.1f}%)  <-- Missed by symbolic (needs neural)")

print("\n  Rejection Breakdown by Garbage Type:")
for gtype in set(list(stats["invalid"]["fail_types"].keys()) + list(stats["invalid"]["pass_types"].keys())):
    failed = stats["invalid"]["fail_types"].get(gtype, 0)
    passed = stats["invalid"]["pass_types"].get(gtype, 0)
    tot = failed + passed
    print(f"    {gtype:<25} {failed}/{tot} blocked ({failed/tot*100:.0f}%)")

print("\n" + "=" * 60)
if v_pass/v_total > 0.95:
    print("✅ FILTER IS SAFE (High Recall). It doesn't break real proofs.")
else:
    print("❌ FILTER IS TOO AGGRESSIVE. It's destroying valid proofs.")
    
print(f"🛡️  FILTER SAVES LEAN CALLS: It instantly zeroes out {i_fail/i_total*100:.1f}% of garbage.")
