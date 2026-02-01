from lean_dojo_v2.lean_dojo import trace
from lean_dojo_v2.lean_dojo.data_extraction.lean import LeanGitRepo
import os

repo = LeanGitRepo(
    "https://github.com/leanprover-community/mathlib4",
    "9837ca9d65d9de6fad1ef4381750ca688774e608",
)

print("Loading trace data from cache (build_deps=True)...")
# This will use the cached trace data (no rebuild needed if cache exists!)
traced = trace(repo, build_deps=True)

# Get all theorems
all_theorems = traced.get_traced_theorems()
print(f"Total theorems in mathlib4: {len(all_theorems)}")

# Filter for Algebra theorems
algebra_theorems = [
    thm for thm in all_theorems 
    if 'Algebra' in thm.theorem.full_name or 'Mathlib.Algebra' in str(thm.file_path)
]

print(f"\nTotal Algebra theorems: {len(algebra_theorems)}")

# Show first 10 Algebra theorems with details
print("\n=== First 10 Algebra Theorems ===")
for i, thm in enumerate(algebra_theorems[:10]):
    tactics = thm.get_traced_tactics()
    premises = thm.get_premise_full_names()
    print(f"\n{i+1}. {thm.theorem.full_name}")
    print(f"   File: {thm.file_path}")
    print(f"   Tactics: {len(tactics)}")
    print(f"   Premises: {len(premises)}")
    if tactics:
        print(f"   First tactic: {tactics[0].tactic}")

# Save Algebra theorem names to file
output_file = "algebra_theorems.txt"
print(f"\n\nSaving {len(algebra_theorems)} Algebra theorem names to {output_file}...")
with open(output_file, 'w') as f:
    for thm in algebra_theorems:
        f.write(f"{thm.theorem.full_name}\n")

print(f"✅ Saved to {output_file}")
