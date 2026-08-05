import json
import os
import subprocess
import tempfile
import concurrent.futures
from tqdm import tqdm

IMPORTS = """
import Lean
"""

def verify_proof(proof_full_text: str) -> bool:
    """
    Checks if a proof is valid.
    Rules:
    1. Must compile with Lean.
    2. Must NOT contain 'sorry' or 'admit'.
    """
    
    # 1. Check for forbidden keywords before even running Lean
    # This is faster and ensures we don't accidentally label 'sorry' as valid if Lean accepts it
    if "sorry" in proof_full_text or "admit" in proof_full_text:
        return False
        
    # Construct the full file content
    # The proof_full_text now includes "theorem ... := by ..."
    full_content = f"{IMPORTS}\n\n{proof_full_text}\n"
    
    # Create temp file
    with tempfile.NamedTemporaryFile(suffix=".lean", mode="w", delete=False) as tmp:
        tmp.write(full_content)
        tmp_path = tmp.name
        
    try:
        # Run lean
        result = subprocess.run(
            ["lean", tmp_path],
            capture_output=True,
            text=True,
            timeout=10
        )
        
        if result.returncode == 0:
            return True
        else:
            return False
            
    except Exception:
        return False
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def main():
    INPUT_FILE = "raw_proof_attempts.jsonl"
    OUTPUT_FILE = "dataset_labeled.jsonl"
    
    if not os.path.exists(INPUT_FILE):
        print(f"Input file {INPUT_FILE} not found!")
        return
        
    print(f"Reading from {INPUT_FILE}...")
    with open(INPUT_FILE) as f:
        lines = f.readlines()
        
    data = [json.loads(line) for line in lines]
    print(f"Labeling {len(data)} proofs...")
    
    results = []
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        futures = []
        for item in data:
            # We verify the FULL proof text now
            futures.append(
                executor.submit(verify_proof, item["proof_attempt"])
            )
            
        for i, future in tqdm(enumerate(futures), total=len(futures)):
             is_valid = future.result()
             
             item = data[i]
             item["label"] = 1 if is_valid else 0
             results.append(item)
             
    print(f"Writing results to {OUTPUT_FILE}...")
    with open(OUTPUT_FILE, "w") as f:
        for res in results:
            f.write(json.dumps(res) + "\n")
            
    # Stats
    positives = sum(1 for r in results if r["label"] == 1)
    negatives = len(results) - positives
    print(f"Stats: {positives} Valid, {negatives} Invalid")
    print(f"Positivity Rate: {positives/len(results):.2%}")
    
    # Manual Verification
    print("\n--- Sample Valid Proof ---")
    valid_samples = [r for r in results if r["label"] == 1]
    if valid_samples:
        print(valid_samples[0]["proof_attempt"])
    else:
        print("None found.")

if __name__ == "__main__":
    main()
