#!/usr/bin/env python3
"""
Verify mutations using Pantograph and label them correctly.
Sequential processing to avoid async event loop conflicts.
"""

import json
import sys
from pathlib import Path
from tqdm import tqdm

# Add pantograph to path
sys.path.insert(0, str(Path.home() / "lean_projects/leandojo_v2/v2env/lib/python3.11/site-packages"))

from pantograph.server import Server

# Configuration
PROJECT_PATH = "/Users/ayaansiddiqui/.cache/lean_dojo/leanprover-community-mathlib4-9837ca9d65d9de6fad1ef4381750ca688774e608/mathlib4_d"
INPUT_FILE = "dataset_mutation_mathlib_850.jsonl"
OUTPUT_FILE = "dataset_mutation_mathlib_850_verified.jsonl"

def verify_proof(server: Server, stmt: str, tactics: list) -> bool:
    """Verify if a proof is valid using Pantograph."""
    try:
        # Start goal
        goal_state = server.goal_start(stmt)
        
        # Check for errors
        if not goal_state:
            return False
        if hasattr(goal_state, 'error') and goal_state.error:
            return False
        
        # Apply tactics
        for tactic in tactics:
            if not goal_state.goals:
                break  # Already proved
            
            goal_state = server.goal_tactic(goal_state, tactic)
            
            if hasattr(goal_state, 'error') and goal_state.error:
                return False
        
        # Check if all goals solved
        return len(goal_state.goals) == 0
        
    except Exception as e:
        return False

def main():
    print("="*60)
    print("PANTOGRAPH VERIFICATION")
    print("="*60)
    print(f"Input: {INPUT_FILE}")
    print(f"Output: {OUTPUT_FILE}")
    print(f"Project: {PROJECT_PATH}")
    print("="*60)
    
    # Load data
    print("\nLoading data...")
    with open(INPUT_FILE, 'r') as f:
        data = [json.loads(line) for line in f]
    
    print(f"Loaded {len(data)} samples")
    
    # Initialize Pantograph server
    print("\nInitializing Pantograph server...")
    print("(This may take a minute...)")
    
    try:
        server = Server(project_path=PROJECT_PATH)
        print("✅ Server initialized successfully!")
    except Exception as e:
        print(f"❌ Failed to initialize server: {e}")
        print("\nTrying to diagnose the issue...")
        import subprocess
        result = subprocess.run(
            ["lake", "env", "lean", "--version"],
            cwd=PROJECT_PATH,
            capture_output=True,
            text=True
        )
        print(f"Lean version check: {result.stdout}")
        return
    
    # Verify each sample
    print(f"\nVerifying {len(data)} samples...")
    verified_data = []
    stats = {"gold_valid": 0, "gold_invalid": 0, "mut_valid": 0, "mut_invalid": 0}
    
    for item in tqdm(data, desc="Verifying"):
        stmt = item["theorem_statement"]
        tactics = item["tactics"]
        is_gold = item["mutation_type"] == "gold"
        
        # Verify with Pantograph
        is_valid = verify_proof(server, stmt, tactics)
        
        # Update label
        item["label"] = 1 if is_valid else 0
        item["verified"] = True
        
        verified_data.append(item)
        
        # Track statistics
        if is_gold:
            if is_valid:
                stats["gold_valid"] += 1
            else:
                stats["gold_invalid"] += 1
        else:
            if is_valid:
                stats["mut_valid"] += 1
            else:
                stats["mut_invalid"] += 1
    
    # Save verified data
    print(f"\nSaving verified data to {OUTPUT_FILE}...")
    with open(OUTPUT_FILE, 'w') as f:
        for item in verified_data:
            f.write(json.dumps(item) + "\n")
    
    # Print statistics
    print("\n" + "="*60)
    print("VERIFICATION STATISTICS")
    print("="*60)
    print(f"Gold proofs:")
    print(f"  Valid:   {stats['gold_valid']}")
    print(f"  Invalid: {stats['gold_invalid']}")
    print(f"  Success rate: {stats['gold_valid']/(stats['gold_valid']+stats['gold_invalid'])*100:.1f}%")
    print(f"\nMutations:")
    print(f"  Valid:   {stats['mut_valid']}")
    print(f"  Invalid: {stats['mut_invalid']}")
    print(f"  Accidentally valid: {stats['mut_valid']/(stats['mut_valid']+stats['mut_invalid'])*100:.1f}%")
    print(f"\nTotal samples: {len(verified_data)}")
    print(f"Valid samples: {stats['gold_valid'] + stats['mut_valid']}")
    print(f"Invalid samples: {stats['gold_invalid'] + stats['mut_invalid']}")
    
    print(f"\n✅ Verification complete!")
    print(f"Saved to: {OUTPUT_FILE}")
    
    # Close server
    server._close()

if __name__ == "__main__":
    main()
