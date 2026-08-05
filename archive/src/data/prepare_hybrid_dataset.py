import json
import random
from tqdm import tqdm

def load_jsonl(path):
    data = []
    with open(path) as f:
        for line in f:
            if line.strip():
                try:
                    data.append(json.loads(line))
                except: pass
    return data

def main():
    print("Preparing Hybrid Dataset: 97 Algebra + 50 MiniF2F...")
    
    # 1. Load Algebra Mutations (97 * 50ish)
    algebra_path = "dataset_mutation.jsonl"
    try:
        algebra_data = load_jsonl(algebra_path)
        # Check unique theorems
        unique_alg = set(d.get('theorem_name') for d in algebra_data)
        print(f"Loaded {len(algebra_data)} Algebra samples ({len(unique_alg)} unique theorems).")
        
        # If it's not exactly 97, maybe filtering is needed?
        # Assuming dataset_mutation.jsonl IS the result of processing the 97 theorems.
    except FileNotFoundError:
        print(f"Error: {algebra_path} not found!")
        return

    # 2. Load MiniF2F Mutations 
    minif2f_path = "minif2f_mutations.jsonl"
    try:
        minif2f_data = load_jsonl(minif2f_path)
        
        # Group by theorem name to split cleanly
        minif2f_by_thm = {}
        for d in minif2f_data:
            name = d.get('theorem_name')
            if name not in minif2f_by_thm:
                minif2f_by_thm[name] = []
            minif2f_by_thm[name].append(d)
            
        unique_mini = list(minif2f_by_thm.keys())
        print(f"Loaded {len(minif2f_data)} MiniF2F samples ({len(unique_mini)} unique theorems).")
        
        # Split: First 50 for Train, Rest (17) for Test
        train_thms = unique_mini[:50]
        test_thms = unique_mini[50:]
        
        print(f"MiniF2F Split: {len(train_thms)} Train, {len(test_thms)} Test.")
        
        minif2f_train = []
        for name in train_thms:
            minif2f_train.extend(minif2f_by_thm[name])
            
        minif2f_test = []
        for name in test_thms:
            minif2f_test.extend(minif2f_by_thm[name])
            
    except FileNotFoundError:
        print(f"Error: {minif2f_path} not found!")
        return

    # 3. Combine Algebra + MiniF2F Train
    hybrid_train = algebra_data + minif2f_train
    print(f"\nFinal Training Set Size: {len(hybrid_train)}")
    print(f"  - Algebra: {len(algebra_data)}")
    print(f"  - MiniF2F: {len(minif2f_train)}")
    
    # Save Train
    train_file = "train_hybrid_algebra_minif2f.jsonl"
    with open(train_file, 'w') as f:
        for d in hybrid_train:
            f.write(json.dumps(d) + "\n")
    print(f"Saved training data to {train_file}")
    
    # Save Test (MiniF2F OOD)
    test_file = "test_minif2f_ood.jsonl"
    with open(test_file, 'w') as f:
        for d in minif2f_test:
            f.write(json.dumps(d) + "\n")
    print(f"Saved OOD test data to {test_file}")

if __name__ == "__main__":
    main()
