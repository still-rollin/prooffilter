import json
import os
import random

def check_resources():
    print("="*40)
    print("FINAL INVENTORY CHECK")
    print("="*40)
    
    # 1. Check Massive Data
    file_path = "mathlib_massive_all.json"
    if not os.path.exists(file_path):
        print(f"❌ CRITICAL: {file_path} MISSING!")
        return
        
    size_mb = os.path.getsize(file_path) / (1024*1024)
    print(f"File Size: {size_mb:.2f} MB")
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        print(f"❌ CRITICAL: JSON Load Error: {e}")
        return

    print(f"Total Theorems: {len(data)}")
    
    total_steps = sum(len(thm['proof_steps']) for thm in data)
    print(f"Total Proof Steps (Training Samples): {total_steps}")
    
    print("\n--- Random Sample Inspection ---")
    sample = random.choice(data)
    print(f"Theorem: {sample['theorem_name']}")
    step = random.choice(sample['proof_steps'])
    print(f"State: {step['state_before'][:100]}...") # Truncate
    print(f"Tactic: {step['tactic']}")
    
    if "\u00b7" in step['tactic'] or "\u22a2" in step['state_before']:
        print("✅ Unicode detected correctly.")
    else:
        print("⚠️ Warning: No unicode symbols seen in sample (might be coincidence or encoding issue).")
        
    print("\n✅ DATASET IS READY FOR MASSIVE TRAINING.")

if __name__ == "__main__":
    check_resources()
