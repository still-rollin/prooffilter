#!/usr/bin/env python3
"""
OPTIMIZED batched Lean verification.
Key optimizations:
1. Batch theorems to amortize 'import Mathlib' cost
2. Temp files outside Mathlib directory
3. Proper timeout handling
4. Optimal worker count for macOS
"""

import json
import subprocess
import tempfile
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import os

# Configuration
INPUT_FILE = "dataset_mutation_mathlib_850.jsonl"
OUTPUT_FILE = "dataset_mutation_mathlib_850_verified.jsonl"
MATHLIB_PATH = Path("/Users/ayaansiddiqui/.cache/lean_dojo/leanprover-community-mathlib4-9837ca9d65d9de6fad1ef4381750ca688774e608/mathlib4_d")
BATCH_SIZE = 30  # Theorems per Lean invocation
NUM_WORKERS = min(6, multiprocessing.cpu_count())  # Optimal for macOS
TIMEOUT = 30  # Seconds per batch

def create_batch_file(batch_items):
    """
    Create a Lean file with multiple theorems.
    Returns: (lean_code, item_indices)
    """
    theorems = []
    indices = []
    
    for i, item in batch_items:
        indices.append(i)
        stmt = item["theorem_statement"]
        tactics = item["tactics"]
        
        # Convert tactics to Lean
        tactics_str = "\n  ".join(tactics)
        
        # FIXED: Proper theorem header
        # stmt already contains the full signature like "∀ (n : Nat), ..."
        theorem_code = f"""
theorem test_theorem_{i} : {stmt} := by
  {tactics_str}
"""
        theorems.append(theorem_code)
    
    # Combine into single file
    lean_code = "import Mathlib\n\n" + "\n".join(theorems)
    
    return lean_code, indices

def verify_batch(batch_with_id):
    """
    Verify a batch of theorems.
    Returns: list of (index, is_valid, timed_out)
    """
    batch_id, batch_items = batch_with_id
    
    # Create batch file
    lean_code, indices = create_batch_file(batch_items)
    
    # Write to temp file OUTSIDE Mathlib directory
    with tempfile.NamedTemporaryFile(
        mode='w',
        suffix='.lean',
        delete=False,
        dir='/tmp'  # Outside Mathlib
    ) as f:
        f.write(lean_code)
        temp_path = Path(f.name)
    
    try:
        # Run Lean from Mathlib directory
        result = subprocess.run(
            ["lake", "env", "lean", str(temp_path)],
            cwd=MATHLIB_PATH,
            capture_output=True,
            text=True,
            timeout=TIMEOUT
        )
        
        # If batch compiles → all valid
        if result.returncode == 0:
            return [(idx, True, False) for idx in indices]
        
        # If batch fails → need to bisect
        # For now, mark all as invalid (conservative)
        # TODO: Could implement bisection for mixed batches
        else:
            # Check stderr for which theorem failed
            stderr = result.stderr
            results = []
            for idx in indices:
                # Simple heuristic: if theorem name appears in error, it failed
                theorem_name = f"test_theorem_{idx}"
                if theorem_name in stderr:
                    results.append((idx, False, False))
                else:
                    # Unclear - mark as invalid to be safe
                    results.append((idx, False, False))
            return results
            
    except subprocess.TimeoutExpired:
        # Timeout - mark all as timeout (not invalid!)
        return [(idx, False, True) for idx in indices]
        
    except Exception as e:
        # Other error - mark as invalid
        return [(idx, False, False) for idx in indices]
        
    finally:
        # Clean up temp file
        if temp_path.exists():
            temp_path.unlink()

def main():
    print("="*60)
    print("OPTIMIZED BATCHED LEAN VERIFICATION")
    print("="*60)
    print(f"Input: {INPUT_FILE}")
    print(f"Output: {OUTPUT_FILE}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Workers: {NUM_WORKERS}")
    print(f"Timeout: {TIMEOUT}s per batch")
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
    
    # Create batches
    batches = []
    for i in range(0, len(data), BATCH_SIZE):
        batch = [(j, data[j]) for j in range(i, min(i + BATCH_SIZE, len(data)))]
        batches.append((i // BATCH_SIZE, batch))
    
    print(f"\nCreated {len(batches)} batches of ~{BATCH_SIZE} theorems each")
    
    # Estimate time
    # Each batch: ~1.5s (import) + 0.1s per theorem
    est_time_per_batch = 1.5 + (BATCH_SIZE * 0.1)
    est_total_time = len(batches) * est_time_per_batch / NUM_WORKERS / 60
    print(f"Estimated time: ~{est_total_time:.0f} minutes\n")
    
    # Verify in parallel
    print(f"Verifying {len(data)} samples in {len(batches)} batches...")
    
    stats = {
        "gold_valid": 0, "gold_invalid": 0, "gold_timeout": 0,
        "mut_valid": 0, "mut_invalid": 0, "mut_timeout": 0
    }
    
    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
        # Submit all batches
        futures = {
            executor.submit(verify_batch, (batch_id, batch)): batch_id 
            for batch_id, batch in batches
        }
        
        # Collect results
        for future in tqdm(as_completed(futures), total=len(batches), desc="Batches"):
            batch_results = future.result()
            
            for index, is_valid, timed_out in batch_results:
                # Update item
                data[index]["label"] = 1 if is_valid else 0
                data[index]["verified"] = not timed_out
                data[index]["timeout"] = timed_out
                
                # Update stats
                is_gold = data[index]["mutation_type"] == "gold"
                if is_gold:
                    if timed_out:
                        stats["gold_timeout"] += 1
                    elif is_valid:
                        stats["gold_valid"] += 1
                    else:
                        stats["gold_invalid"] += 1
                else:
                    if timed_out:
                        stats["mut_timeout"] += 1
                    elif is_valid:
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
    print(f"  Timeout: {stats['gold_timeout']}")
    total_gold = stats['gold_valid'] + stats['gold_invalid'] + stats['gold_timeout']
    if total_gold > 0:
        print(f"  Success: {stats['gold_valid']/total_gold*100:.1f}%")
    
    print(f"\nMutations:")
    print(f"  Valid:   {stats['mut_valid']}")
    print(f"  Invalid: {stats['mut_invalid']}")
    print(f"  Timeout: {stats['mut_timeout']}")
    total_mut = stats['mut_valid'] + stats['mut_invalid'] + stats['mut_timeout']
    if total_mut > 0:
        print(f"  Accidentally valid: {stats['mut_valid']/total_mut*100:.1f}%")
    
    print(f"\nTotal verified: {sum(1 for d in data if d['verified'])}")
    print(f"Total timeouts: {sum(1 for d in data if d.get('timeout', False))}")
    
    print(f"\n✅ Done! Saved to: {OUTPUT_FILE}")

if __name__ == "__main__":
    multiprocessing.set_start_method('spawn', force=True)
    main()
