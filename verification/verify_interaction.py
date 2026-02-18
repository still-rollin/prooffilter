
import os
os.environ["GITHUB_ACCESS_TOKEN"] = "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"

import json
from lean_dojo_v2.lean_dojo import *

def verify_interaction():
    try:
        # Define Repo EXACTLY as before
        repo = LeanGitRepo(
            "https://github.com/leanprover-community/mathlib4", 
            "29dcec074de168ac2bf835a77ef68bbe069194c5"
        )
        
        print("Locating Traced Repo (build_deps=False)...")
        # Ensure we use Same parameters as extraction
        traced_repo = trace(repo, build_deps=False)
        print(f"Traced Repo Path: {traced_repo.repo_path}")
        
        # Pick a theorem we know exists
        target_name = "Nat.add_comm" 
        # Or from json if prefer
        
        print(f"Searching for {target_name} to demonstrate interaction...")
        found_thm = None
        
        # Efficient Search: Check common file
        # Or scan
        scan_count = 0
        for t in traced_repo.get_traced_theorems():
            if t.theorem.full_name == target_name:
                found_thm = t.theorem
                break
            scan_count += 1
            if scan_count > 10000: # Timeout search
                 pass
        
        # If specific one not found, take ANY valid one from the start
        if not found_thm:
            print(f"{target_name} not found quickly, picking the first theorem in repo...")
            found_thm = next(iter(traced_repo.get_traced_theorems())).theorem
            
        print(f"Testing Interaction with: {found_thm.full_name}")
        print(f"File: {found_thm.file_path}")

        print("Initializing Dojo...")
        with Dojo(found_thm) as (dojo, init_state):
            print(f"✅ INTERACTION STARTED!")
            print(f"State: {init_state.pp}")
            
    except Exception as e:
        print(f"\n❌ INTERACTION FAILED: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    verify_interaction()
