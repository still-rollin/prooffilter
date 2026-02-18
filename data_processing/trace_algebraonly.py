#!/usr/bin/env python3
"""
Trace AlgebraOnly project using LeanDojo v2.
This follows the official documentation pattern.
"""

import os
os.environ["GITHUB_ACCESS_TOKEN"] = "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"

from lean_dojo_v2.lean_dojo import trace, LeanGitRepo

print("="*60)
print("TRACING ALGEBRAONLY PROJECT")
print("="*60)

# Create repo object pointing to local directory
repo = LeanGitRepo(
    url="/Users/ayaansiddiqui/lean_projects/AlgebraOnly",
    commit="HEAD"  # Use current state
)

print(f"Repo: {repo.url}")
print(f"Commit: {repo.commit}")
print("\nStarting trace...")
print("(This may take 1-5 minutes...)")

try:
    # Trace the project
    traced_repo = trace(repo, build_deps=True)
    
    print(f"\n✅ Tracing complete!")
    
    # Get all theorems
    all_theorems = traced_repo.get_traced_theorems()
    print(f"\nTotal theorems traced: {len(all_theorems)}")
    
    # Filter for Mathlib Algebra theorems
    algebra_theorems = [
        thm for thm in all_theorems 
        if 'Mathlib/Algebra' in str(thm.file_path) or 
           'Mathlib/GroupTheory' in str(thm.file_path) or
           'Mathlib/Data' in str(thm.file_path)
    ]
    
    print(f"Algebra/Data theorems: {len(algebra_theorems)}")
    
    # Show sample
    print("\n=== Sample Theorems ===")
    for i, thm in enumerate(algebra_theorems[:20]):
        tactics = thm.get_traced_tactics()
        print(f"\n{i+1}. {thm.theorem.full_name}")
        print(f"   File: {thm.file_path}")
        print(f"   Tactics: {len(tactics)}")
    
    # Save theorem data
    import json
    theorem_data = []
    for thm in algebra_theorems:
        tactics = thm.get_traced_tactics()
        tactic_list = [str(t.tactic) for t in tactics]
        
        theorem_data.append({
            "name": thm.theorem.full_name,
            "file": str(thm.file_path),
            "statement": str(thm.theorem.type),
            "tactics": tactic_list,
            "num_tactics": len(tactics)
        })
    
    with open("traced_algebra_clean.json", 'w') as f:
        json.dump(theorem_data, f, indent=2)
    
    print(f"\n✅ Saved {len(theorem_data)} theorems to traced_algebra_clean.json")
    
except Exception as e:
    print(f"\n❌ Tracing failed: {e}")
    import traceback
    traceback.print_exc()
