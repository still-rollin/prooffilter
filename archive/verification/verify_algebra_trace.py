#!/usr/bin/env python3
"""
Trace AlgebraOnly project and verify we get Algebra theorems.
"""

import os
os.environ["GITHUB_ACCESS_TOKEN"] = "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"

from lean_dojo_v2.lean_dojo import trace, LeanGitRepo
import json

def main():
    print("=" * 70)
    print("TRACING ALGEBRAONLY PROJECT (UPDATED WITH ACTUAL THEOREM USAGE)")
    print("=" * 70)
    
    repo = LeanGitRepo(
        "/Users/ayaansiddiqui/lean_projects/AlgebraOnly",
        "c161d76"  # The commit with actual theorem usage
    )
    
    print(f"\nRepo: {repo.url}")
    print(f"Commit: {repo.commit}")
    print("\nStarting trace (1-5 minutes)...\n")
    
    # Trace the project
    traced = trace(repo, build_deps=True)
    
    print("\n" + "=" * 70)
    print("TRACE COMPLETE - ANALYZING RESULTS")
    print("=" * 70 + "\n")
    
    # Get all theorems
    all_theorems = traced.get_traced_theorems()
    print(f"Total theorems traced: {len(all_theorems)}")
    
    # Analyze by directory
    from collections import defaultdict
    by_dir = defaultdict(int)
    for thm in all_theorems:
        path_str = str(thm.file_path)
        parts = path_str.split('/')
        if len(parts) > 1:
            by_dir[parts[0]] += 1
    
    print("\n=== Theorems by Directory ===")
    for dir_name in sorted(by_dir.keys()):
        print(f"  {dir_name}: {by_dir[dir_name]}")
    
    # Filter for Mathlib Algebra theorems
    algebra_theorems = [
        thm for thm in all_theorems 
        if 'Mathlib' in str(thm.file_path) and 
        ('Algebra' in str(thm.file_path) or 'GroupTheory' in str(thm.file_path) or 
         'Data' in str(thm.file_path))
    ]
    
    print(f"\n✅ Algebra/Data theorems: {len(algebra_theorems)}")
    
    # Show examples with tactics
    print("\n=== Sample Algebra Theorems (with tactics) ===")
    count = 0
    for thm in algebra_theorems:
        tactics = thm.get_traced_tactics()
        if len(tactics) > 0 and count < 10:
            print(f"\n{count+1}. {thm.theorem.full_name}")
            print(f"   File: {thm.file_path}")
            print(f"   Tactics: {len(tactics)}")
            first_tactic = str(tactics[0].tactic)[:80]
            print(f"   First: {first_tactic}...")
            count += 1
    
    # Save results
    output = {
        "total_theorems": len(all_theorems),
        "algebra_theorems": len(algebra_theorems),
        "theorem_names": [thm.theorem.full_name for thm in algebra_theorems[:100]],
        "by_directory": dict(by_dir)
    }
    
    with open("algebra_trace_results.json", "w") as f:
        json.dump(output, f, indent=2)
    
    print(f"\n{'=' * 70}")
    print(f"✅ SUCCESS! Extracted {len(algebra_theorems)} Algebra theorems")
    print(f"✅ Results saved to algebra_trace_results.json")
    print(f"{'=' * 70}\n")

if __name__ == "__main__":
    main()
