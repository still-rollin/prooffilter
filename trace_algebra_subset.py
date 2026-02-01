#!/usr/bin/env python3
"""
Trace the algebra_subset project using LeanDojo v2.
This is the CORRECT way per LeanDojo documentation.
"""

import os
os.environ["GITHUB_ACCESS_TOKEN"] = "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"

from lean_dojo_v2.lean_dojo import trace, LeanGitRepo
from pathlib import Path

# Point to our local algebra_subset project
PROJECT_PATH = Path("/Users/ayaansiddiqui/lean_projects/leandojo_v2/algebra_subset")

print("="*60)
print("TRACING ALGEBRA_SUBSET PROJECT")
print("="*60)
print(f"Project: {PROJECT_PATH}")
print(f"This will trace only the Algebra modules we imported.")
print("="*60)

# Create a LeanGitRepo pointing to local directory
# (LeanDojo v2 can trace local repos too)
print("\nInitializing trace...")

try:
    # Trace the project
    traced_repo = trace(PROJECT_PATH)
    
    print(f"\n✅ Tracing complete!")
    print(f"Traced repo: {traced_repo}")
    
    # Get all theorems
    theorems = traced_repo.get_traced_theorems()
    print(f"\nTotal theorems traced: {len(theorems)}")
    
    # Show sample
    print("\n=== Sample Theorems ===")
    for i, thm in enumerate(theorems[:10]):
        print(f"\n{i+1}. {thm.theorem.full_name}")
        print(f"   File: {thm.file_path}")
        print(f"   Tactics: {len(thm.get_traced_tactics())}")
    
    # Save theorem list
    import json
    theorem_data = []
    for thm in theorems:
        tactics = thm.get_traced_tactics()
        theorem_data.append({
            "name": thm.theorem.full_name,
            "file": str(thm.file_path),
            "num_tactics": len(tactics),
            "statement": str(thm.theorem.type)
        })
    
    with open("traced_algebra_theorems.json", 'w') as f:
        json.dump(theorem_data, f, indent=2)
    
    print(f"\n✅ Saved theorem list to traced_algebra_theorems.json")
    
except Exception as e:
    print(f"\n❌ Tracing failed: {e}")
    import traceback
    traceback.print_exc()
