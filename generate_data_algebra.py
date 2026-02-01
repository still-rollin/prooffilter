import json
import os
import random
import time
import concurrent.futures
from typing import List, Dict, Any, Set, Tuple
from tqdm import tqdm
from pantograph.server import Server

# Copy functions from original script if needed, or import them.
# For safety, I'll copy the core logic as it's short, to avoid import mismatch issues.

# --- CONFIGURATION ---
NUM_WORKERS = 4
ATTEMPTS_PER_OP = 50 
MAX_STEPS = 50
PROJECT_NAME = "/Users/ayaansiddiqui/.cache/lean_dojo/leanprover-community-mathlib4-9837ca9d65d9de6fad1ef4381750ca688774e608/mathlib4_d"
DATASET_FILE = "algebra_dataset_clean.json"
OUTPUT_FILE = "dataset_mutation_algebra.jsonl"

VOCAB = {"intro", "intros", "simp", "assumption", "cases", "constructor", "repeat", "rfl", "rw", "specialize", "apply", "left", "right", "trivial", "induction"}

def mutate_delete(gold: List[str]) -> List[str]:
    if len(gold) <= 1: return gold
    mut = list(gold)
    mut.pop(random.randrange(len(mut)))
    return mut

def mutate_swap(gold: List[str]) -> List[str]:
    if len(gold) <= 1: return gold
    mut = list(gold)
    i, j = random.sample(range(len(mut)), 2)
    mut[i], mut[j] = mut[j], mut[i]
    return mut

def mutate_replace(gold: List[str]) -> List[str]:
    if not gold: return gold
    mut = list(gold)
    idx = random.randrange(len(mut))
    mut[idx] = random.choice(list(VOCAB))
    return mut

def mutate_truncate(gold: List[str]) -> List[str]:
    if len(gold) <= 1: return gold
    cut = random.randrange(1, len(gold))
    return gold[:cut]

def verify_proof(server: Server, stmt: str, tactics: List[str]) -> bool:
    try:
        goal_state = server.goal_start(stmt)
        if not goal_state or (hasattr(goal_state, 'error') and goal_state.error):
             return False
        
        for tac in tactics:
            before_goals = len(goal_state.goals) if goal_state.goals else 0
            if before_goals == 0: break # Already done?

            goal_state = server.goal_tactic(goal_state, tac)
            
            if hasattr(goal_state, 'error') and goal_state.error:
                return False
                
        return len(goal_state.goals) == 0
    except Exception:
        return False

def worker(theorems_batch, worker_id):
    server = Server(project_path=PROJECT_NAME)
    results = []
    
    for thm in theorems_batch:
        stmt = thm["stmt"]
        gold = thm["gold"]
        name = thm["name"]
        
        # 1. Verify Gold (Sanity check)
        # Using a stronger timeout logic might be needed for heavy algebra
        is_gold_valid = verify_proof(server, stmt, gold)
        
        # Save gold (positive sample)
        results.append({
            "theorem_name": name,
            "theorem_statement": stmt,
            "tactics": gold,
            "label": 1 if is_gold_valid else 0, # Should be 1
            "mutation_type": "gold"
        })
        
        if not is_gold_valid:
            continue
            
        # 2. Generate Mutations (Negatives)
        # We try to generate ATTEMPTS_PER_OP mutations of each type
        
        tasks = [
            ("delete", mutate_delete),
            ("swap", mutate_swap),
            ("replace", mutate_replace),
            ("truncate", mutate_truncate)
        ]
        
        for m_name, m_func in tasks:
            for _ in range(5): # Fewer attempts for demo, can be increased
                mutant = m_func(gold)
                if mutant == gold: continue
                
                # Check validity
                is_valid = verify_proof(server, stmt, mutant)
                
                results.append({
                    "theorem_name": name,
                    "theorem_statement": stmt,
                    "tactics": mutant,
                    "label": 1 if is_valid else 0,
                    "mutation_type": m_name
                })

    server._close()
    return results

def main():
    with open(DATASET_FILE, 'r') as f:
        THEOREMS = json.load(f)
    
    print(f"Loaded {len(THEOREMS)} theorems from {DATASET_FILE}")
    print(f"Using Mathlib Cache: {PROJECT_NAME}")
    
    # Split work
    chunk_size = (len(THEOREMS) + NUM_WORKERS - 1) // NUM_WORKERS
    chunks = [THEOREMS[i:i+chunk_size] for i in range(0, len(THEOREMS), chunk_size)]
    
    all_data = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
        futures = [executor.submit(worker, chunk, i) for i, chunk in enumerate(chunks)]
        for f in tqdm(concurrent.futures.as_completed(futures), total=NUM_WORKERS):
            all_data.extend(f.result())
            
    print(f"Generated {len(all_data)} samples.")
    
    with open(OUTPUT_FILE, 'w') as f:
        for item in all_data:
            f.write(json.dumps(item) + "\n")
            
    print(f"Saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
