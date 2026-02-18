#!/usr/bin/env python3
"""
Verify mutations by calling Lean directly on temporary files.
No Pantograph needed - just lean CLI!
"""

import json
import subprocess
import tempfile
from pathlib import Path
from tqdm import tqdm

# Configuration
INPUT_FILE = "dataset_mutation_mathlib_850.jsonl"
OUTPUT_FILE = "dataset_mutation_mathlib_850_verified.jsonl"
MATHLIB_PATH = Path("/Users/ayaansiddiqui/.cache/lean_dojo/leanprover-community-mathlib4-9837ca9d65d9de6fad1ef4381750ca688774e608/mathlib4_d")

def verify_with_lean(stmt: str, tactics: list) -> bool:
    """
    Verify a proof by creating a temporary .lean file and running lean on it.
    """
    # Convert tactics list to Lean proof
    tactics_str = "\n  ".join(tactics)
    
    # Create Lean file content
    lean_code = f"""import Mathlib

theorem test_theorem {stmt} := by
  {tactics_str}
"""
    
    # Write to temporary file in Mathlib directory
    temp_file = MATHLIB_PATH / "TempVerify.lean"
    
    try:
        with open(temp_file, 'w') as f:
            f.write(lean_code)
        
        # Run lean on the file
        result = subprocess.run(
            ["lake", "env", "lean", "TempVerify.lean"],
            cwd=MATHLIB_PATH,
            capture_output=True,
            text=True,
            timeout=10
        )
        
        # Check if compilation succeeded (no errors)
        is_valid = result.returncode == 0
        
        return is_valid
        
    except subprocess.TimeoutExpired:
        return False
    except Exception as e:
        return False
    finally:
        # Clean up temp file
        if temp_file.exists():
            temp_file.unlink()

def main():
    print("="*60)
    print("LEAN CLI VERIFICATION")
    print("="*60)
    print(f"Input: {INPUT_FILE}")
    print(f"Output: {OUTPUT_FILE}")
    print(f"Mathlib: {MATHLIB_PATH}")
    print("="*60)
    
    # Load data
    print("\nLoading data...")
    with open(INPUT_FILE, 'r') as f:
        data = [json.loads(line) for line in f]
    
    print(f"Loaded {len(data)} samples")
    
    # Test Lean is available
    print("\nTesting Lean CLI...")
    try:
        result = subprocess.run(
            ["lake", "env", "lean", "--version"],
            cwd=MATHLIB_PATH,
            capture_output=True,
            text=True,
            timeout=5
        )
        print(f"✅ Lean version: {result.stdout.strip()}")
    except Exception as e:
        print(f"❌ Failed to run Lean: {e}")
        return
    
    # Verify each sample
    print(f"\nVerifying {len(data)} samples...")
    print("⚠️  This will take a while (~1-2 seconds per sample)")
    print(f"Estimated time: {len(data) * 1.5 / 60:.0f} minutes\n")
    
    verified_data = []
    stats = {"gold_valid": 0, "gold_invalid": 0, "mut_valid": 0, "mut_invalid": 0}
    
    for i, item in enumerate(tqdm(data, desc="Verifying")):
        stmt = item["theorem_statement"]
        tactics = item["tactics"]
        is_gold = item["mutation_type"] == "gold"
        
        # Verify with Lean
        is_valid = verify_with_lean(stmt, tactics)
        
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
        
        # Save progress every 100 samples
        if (i + 1) % 100 == 0:
            with open(OUTPUT_FILE + ".tmp", 'w') as f:
                for v_item in verified_data:
                    f.write(json.dumps(v_item) + "\n")
    
    # Save final verified data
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
    if stats['gold_valid'] + stats['gold_invalid'] > 0:
        print(f"  Success rate: {stats['gold_valid']/(stats['gold_valid']+stats['gold_invalid'])*100:.1f}%")
    
    print(f"\nMutations:")
    print(f"  Valid:   {stats['mut_valid']}")
    print(f"  Invalid: {stats['mut_invalid']}")
    if stats['mut_valid'] + stats['mut_invalid'] > 0:
        print(f"  Accidentally valid: {stats['mut_valid']/(stats['mut_valid']+stats['mut_invalid'])*100:.1f}%")
    
    print(f"\nTotal samples: {len(verified_data)}")
    print(f"Valid samples: {stats['gold_valid'] + stats['mut_valid']}")
    print(f"Invalid samples: {stats['gold_invalid'] + stats['mut_invalid']}")
    
    print(f"\n✅ Verification complete!")
    print(f"Saved to: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
