#!/usr/bin/env python3
"""
ALTERNATIVE SOLUTION: Use pre-traced Mathlib from LeanDojo's cache/S3.
Instead of tracing AlgebraOnly, directly load the traced Mathlib repo.
"""
from lean_dojo_v2.lean_dojo import LeanGitRepo, trace
import json

def main():
    print("=" * 70)
    print("LOADING PRE-TRACED MATHLIB FROM LEANDOJO CACHE")
    print("=" * 70)
    
    # Use the LeanDojo Benchmark 4 mathlib commit (pre-traced on S3!)
    mathlib_repo = LeanGitRepo(
        "https://github.com/leanprover-community/mathlib4",
        "29dcec074de168ac2bf835a77ef68bbe069194c5"
    )
    
    print(f"\nMathlib repo: {mathlib_repo.url}")
    print(f"Commit: {mathlib_repo.commit}")
    print("\nAttempting to load from cache (or download from S3)...")
    print("This may take a few minutes if downloading from S3...\n")
    
    # This will use cached/S3 traced mathlib instead of tracing from scratch
    traced = trace(mathlib_repo, build_deps=False)
    
    print("\n" + "=" * 70)
    print("SUCCESS - ANALYZING MATHLIB THEOREMS")
    print("=" * 70 + "\n")
    
    all_theorems = traced.get_traced_theorems()
    print(f"Total Mathlib theorems: {len(all_theorems)}")
    
    # Filter for Algebra
    algebra_theorems = [
        thm for thm in all_theorems
        if 'Algebra' in thm.file_path or 'GroupTheory' in thm.file_path
    ]
    
    print(f"Algebra/GroupTheory theorems: {len(algebra_theorems)}")
    
    # Show examples with tactics
    print("\n=== Sample Algebra Theorems (with tactics) ===")
    count = 0
    for thm in algebra_theorems:
        tactics = thm.get_traced_tactics()
        if len(tactics) > 0 and count < 10:
            print(f"\n{count+1}. {thm.theorem.full_name}")
            print(f"   File: {thm.file_path}")
            print(f"   Tactics: {len(tactics)}")
            print(f"   First: {str(tactics[0].tactic)[:60]}...")
            count += 1
    
    # Save first 1000 for your research
    output = {
        "total_algebra_theorems": len(algebra_theorems),
        "sample_theorems": []
    }
    
    for thm in algebra_theorems[:1000]:
        tactics = thm.get_traced_tactics()
        if len(tactics) > 0:
            output["sample_theorems"].append({
                "name": thm.theorem.full_name,
                "file": thm.file_path,
                "statement": str(thm.get_theorem_statement()),
                "num_tactics": len(tactics),
                "tactics": [str(t.tactic) for t in tactics[:5]]  # First 5 tactics
            })
    
    with open("mathlib_algebra_theorems.json", "w") as f:
        json.dump(output, f, indent=2)
    
    print(f"\n{'=' * 70}")
    print(f"✅ Extracted {len(output['sample_theorems'])} Algebra theorems with tactics")
    print(f"✅ Saved to mathlib_algebra_theorems.json")
    print(f"{'=' * 70}\n")

if __name__ == "__main__":
    main()
