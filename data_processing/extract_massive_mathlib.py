import json
import os
import sys
from lean_dojo_v2.lean_dojo import LeanGitRepo, trace, TracedFile
from tqdm import tqdm

# Set Token if not set (for safety)
# Usually set via env var
if "GITHUB_ACCESS_TOKEN" not in os.environ:
    # prompt user or error
    pass

OUTPUT_FILE = "mathlib_massive_all.json"

def main():
    print("=" * 80)
    print("EXTRACTING MASSIVE MATHLIB DATASET (The 'Insanely Good' Plan)")
    print("=" * 80)

    # Use the same Repo we cached
    repo = LeanGitRepo(
        "https://github.com/leanprover-community/mathlib4",
        "29dcec074de168ac2bf835a77ef68bbe069194c5"
    )

    print(f"Loading traced repo from cache: {repo.commit}...")
    traced_repo = trace(repo, build_deps=False)
    
    print("\nScan complete. Extracting theorems from ALL files...")
    
    all_traced_theorems = traced_repo.get_traced_theorems()
    
    print(f"Found {len(all_traced_theorems)} total verified theorems in Mathlib.")
    print(f"Processing and saving to {OUTPUT_FILE}...")
    
    extracted_data = []
    
    # Iterate with progress bar
    for thm in tqdm(all_traced_theorems):
        try:
            # Basic Info
            stm = thm.get_theorem_statement()
            if not stm: continue
            
            # Tactics
            traced_tactics = thm.get_traced_tactics()
            tactics_json = []
            
            for t in traced_tactics:
                tactics_json.append({
                    "tactic": str(t.tactic),
                    "state_before": str(t.state_before),
                    "state_after": str(t.state_after)
                })
            
            if not tactics_json: continue

            extracted_data.append({
                "theorem_name": thm.theorem.full_name,
                "file_path": str(thm.file_path),
                "statement": stm,
                "proof_steps": tactics_json,
                "num_steps": len(tactics_json)
            })
            
        except Exception as e:
            continue
            
    # Save Massive File (UTF-8 CLEAN)
    print(f"\nFinal Count: {len(extracted_data)} valid theorems extracted.")
    print(f"Saving to {OUTPUT_FILE} (Clean UTF-8)...")
    
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        # ensuring_ascii=False fixes the \uXXXX issue
        json.dump(extracted_data, f, indent=2, ensure_ascii=False)
        
    print("DONE! Massive dataset (Unicode Safe) ready.")

if __name__ == "__main__":
    main()
