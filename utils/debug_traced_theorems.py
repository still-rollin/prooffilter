#!/usr/bin/env python3
"""
Debug script to see what theorems were actually traced.
"""

import os
os.environ["GITHUB_ACCESS_TOKEN"] = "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"

from lean_dojo_v2.lean_dojo import trace, LeanGitRepo
import json

# Trace the project
repo = LeanGitRepo(
    url="/Users/ayaansiddiqui/lean_projects/AlgebraOnly",
    commit="HEAD"
)

traced_repo = trace(repo, build_deps=True)
all_theorems = traced_repo.get_traced_theorems()

print(f"Total theorems: {len(all_theorems)}")

# Show file path patterns
file_paths = set()
for thm in all_theorems[:100]:
    file_paths.add(str(thm.file_path))

print(f"\n=== Sample File Paths ===")
for i, path in enumerate(sorted(file_paths)[:20]):
    print(f"{i+1}. {path}")

# Count by directory
from collections import Counter
dirs = Counter()
for thm in all_theorems:
    path_str = str(thm.file_path)
    if '/' in path_str:
        dir_name = path_str.split('/')[0]
        dirs[dir_name] += 1

print(f"\n=== Theorems by Directory ===")
for dir_name, count in dirs.most_common(20):
    print(f"{dir_name}: {count}")

# Save all theorems with their paths
theorem_data = []
for thm in all_theorems:
    tactics = thm.get_traced_tactics()
    tactic_list = [str(t.tactic) for t in tactics]
    
    theorem_data.append({
        "name": thm.theorem.full_name,
        "file": str(thm.file_path),
        "statement": str(thm.theorem.type),
        "tactics": tactic_list,
        "num_tactics": len(tactics)
    })

with open("all_traced_theorems_debug.json", 'w') as f:
    json.dump(theorem_data, f, indent=2)

print(f"\n✅ Saved all {len(theorem_data)} theorems to all_traced_theorems_debug.json")
