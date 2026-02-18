#!/usr/bin/env python3
"""
FAST parallel verification using Lean CLI.
Runs multiple Lean processes simultaneously.
"""

import json
import subprocess
import tempfile
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

# Configuration
INPUT_FILE = "dataset_mutation_mathlib_850.jsonl"
OUTPUT_FILE = "dataset_mutation_mathlib_850_verified.jsonl"
MATHLIB_PATH = Path("/Users/ayaansiddiqui/.cache/lean_dojo/leanprover-community-mathlib4-9837ca9d65d9de6fad1ef4381750ca688774e608/mathlib4_d")
NUM_WORKERS = 8  # Parallel processes

def verify_with_lean(item_with_index):
    """
    Verify a single proof. Returns (index, is_valid).
    """
    index, item = item_with_index
    stmt = item["theorem_statement"]
    tactics = item["tactics"]
    
    # Convert tactics list to Lean proof
    tactics_str = "\n  ".join(tactics)
    
    # Create Lean file content
    lean_code = f"""import Mathlib

theorem test_theorem {stmt} := by
  {tactics_str}
"""
    
    # Use unique temp file per worker
    temp_file = MATHLIB_PATH / f"TempVerify_{index}.lean"
    
    try:
        with open(temp_file, 'w') as f:
            f.write(lean_code)
        
        # Run lean
        result = subprocess.run(
            ["lake", "env", "lean", temp_file.name],
            cwd=MATHLIB_PATH,
            capture_output=True,
            text=True,
            timeout=10
        )
        
        is_valid = result.returncode == 0
        return (index, is_valid)
        
    except:
        return (index, False)
    finally:
        if temp_file.exists():
            temp_file.unlink()

def main():
    print("="*60)
    print("FAST PARALLEL LEAN VERIFICATION")
    print("="*60)
    print(f"Input: {INPUT_FILE}")
    print(f"Output: {OUTPUT_FILE}")
    print(f"Workers: {NUM_WORKERS}")
    print("="*60)
    
    # Load data
    print("\nLoading data...")
    with open(INPUT_FILE, 'r') as f:
        data = [json.loads(line) for line in f]
    
    print(f"Loaded {len(data)} samples")
    
    # Test Lean
    print("\nTesting Lean CLI...")
    try:
        result = subprocess.run(
            ["lake", "env", "lean", "--version"],
            cwd=MATHLIB_PATH,
            capture_output=True,
            text=True,
            timeout=5
        )
        print(f"✅ {result.stdout.strip()}")
    except Exception as e:
        print(f"❌ Failed: {e}")
        return
    
    # Estimate time
    est_time = len(data) * 1.5 / NUM_WORKERS / 60
    print(f"\nEstimated time: ~{est_time:.0f} minutes with {NUM_WORKERS} workers\n")
    
    # Verify in parallel
    print(f"Verifying {len(data)} samples...")
    
    results = [None] * len(data)
    stats = {"gold_valid": 0, "gold_invalid": 0, "mut_valid": 0, "mut_invalid": 0}
    
    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
        # Submit all tasks
        futures = {
            executor.submit(verify_with_lean, (i, item)): i 
            for i, item in enumerate(data)
        }
        
        # Collect results
        for future in tqdm(as_completed(futures), total=len(data), desc="Verifying"):
            index, is_valid = future.result()
            results[index] = is_valid
            
            # Update item
            data[index]["label"] = 1 if is_valid else 0
            data[index]["verified"] = True
            
            # Update stats
            is_gold = data[index]["mutation_type"] == "gold"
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
    
    # Save
    print(f"\nSaving to {OUTPUT_FILE}...")
    with open(OUTPUT_FILE, 'w') as f:
        for item in data:
            f.write(json.dumps(item) + "\n")
    
    # Stats
    print("\n" + "="*60)
    print("VERIFICATION STATISTICS")
    print("="*60)
    print(f"Gold proofs:")
    print(f"  Valid:   {stats['gold_valid']}")
    print(f"  Invalid: {stats['gold_invalid']}")
    if stats['gold_valid'] + stats['gold_invalid'] > 0:
        print(f"  Success: {stats['gold_valid']/(stats['gold_valid']+stats['gold_invalid'])*100:.1f}%")
    
    print(f"\nMutations:")
    print(f"  Valid:   {stats['mut_valid']}")
    print(f"  Invalid: {stats['mut_invalid']}")
    if stats['mut_valid'] + stats['mut_invalid'] > 0:
        print(f"  Accidentally valid: {stats['mut_valid']/(stats['mut_valid']+stats['mut_invalid'])*100:.1f}%")
    
    print(f"\n✅ Done! Saved to: {OUTPUT_FILE}")

if __name__ == "__main__":
    multiprocessing.set_start_method('spawn', force=True)
    main()
