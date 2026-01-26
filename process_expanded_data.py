import json
import os
import random
import concurrent.futures
from tqdm import tqdm
from pantograph.server import Server

# --- CONFIGURATION ---
NUM_WORKERS = 8 
ATTEMPTS_PER_OP = 200 # Heavy coverage
PROJECT_NAME = "verification_lite"
INPUT_FILE = "dataset_theorems.json"
OUTPUT_FILE = "dataset_mutation_expanded.jsonl"

VOCAB = {"intro", "intros", "simp", "assumption", "cases", "constructor", "repeat", "rfl", "rw", "specialize", "apply", "left", "right", "trivial", "induction"}
ALIASES = {"rewrite": "rw", "intros": "intro", "repeat": "repeat"}

def tokenize(tacs):
    tokens = []
    for t in tacs:
        t_clean = t.strip().split('--')[0].strip() 
        if not t_clean: continue
        parts = t_clean.split()
        if not parts: continue
        head = parts[0].lower().strip('(').strip(')')
        head = ALIASES.get(head, head)
        tokens.append(head if head in VOCAB or head == "intro" else "UNK")
    return tokens

def mutate_delete(gold):
    if len(gold) <= 1: return gold
    mut = list(gold)
    mut.pop(random.randrange(len(mut)))
    return mut

def mutate_replace(gold):
    mut = list(gold)
    idx = random.randrange(len(mut))
    mut[idx] = random.choice(list(VOCAB))
    return mut

def mutate_truncate(gold):
    if len(gold) <= 1: return gold
    return gold[:random.randrange(1, len(gold))]

def mutate_swap(gold):
    if len(gold) < 2: return gold
    mut = list(gold)
    i, j = random.sample(range(len(mut)), 2)
    mut[i], mut[j] = mut[j], mut[i]
    return mut

def mutate_insert(gold):
    mut = list(gold)
    # Insert anywhere including beginning and end
    idx = random.randrange(len(mut) + 1)
    mut.insert(idx, random.choice(list(VOCAB)))
    return mut

def mutate_noise(gold):
    # Radical noise: swap then insert
    mut = mutate_swap(gold)
    return mutate_insert(mut)

def execute_and_label(server, stmt, tacs):
    try:
        state = server.goal_start(stmt)
        for tac in tacs:
            state = server.goal_tactic(state, tac)
        if not state.goals:
            return {"valid": True, "reason": "success"}
        else:
            return {"valid": False, "reason": "goals_left"}
    except Exception as e:
        return {"valid": False, "reason": f"error: {str(e)}"}

def task(thm):
    server = Server(project_path=PROJECT_NAME)
    results = []
    seen_proofs = set()

    # 1. Gold
    res = execute_and_label(server, thm["stmt"], thm["gold"])
    results.append({
        "theorem_name": thm["name"],
        "theorem_statement": thm["stmt"],
        "raw_tactics": thm["gold"],
        "tokenized_tactics": tokenize(thm["gold"]),
        "source": "gold",
        "label": 1 if res["valid"] else 0
    })
    seen_proofs.add(tuple(thm["gold"]))
    
    # 2. Heavy Mutations
    ops = [
        ("delete", mutate_delete), 
        ("replace", mutate_replace), 
        ("truncate", mutate_truncate), 
        ("swap", mutate_swap),
        ("insert", mutate_insert),
        ("noise", mutate_noise)
    ]
    
    # Target ~150-200 mutations per theorem to reach 30k+
    for op_name, op_func in ops:
        for _ in range(ATTEMPTS_PER_OP):
            mut_tacs = op_func(thm["gold"])
            tacs_tuple = tuple(mut_tacs)
            if tacs_tuple in seen_proofs: continue
            
            res = execute_and_label(server, thm["stmt"], mut_tacs)
            results.append({
                "theorem_name": thm["name"],
                "theorem_statement": thm["stmt"],
                "raw_tactics": mut_tacs,
                "tokenized_tactics": tokenize(mut_tacs),
                "source": f"mutation_{op_name}",
                "label": 1 if res["valid"] else 0
            })
            seen_proofs.add(tacs_tuple)
    
    server._close()
    return results

def main():
    if not os.path.exists(INPUT_FILE):
        print(f"Error: {INPUT_FILE} not found.")
        return

    with open(INPUT_FILE) as f:
        theorems = json.load(f)

    print(f"Generating massive dataset for {len(theorems)} base theorems...")
    
    all_results_count = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
        futures = {executor.submit(task, thm): thm["name"] for thm in theorems}
            
        with open(OUTPUT_FILE, "w") as f:
            for future in tqdm(concurrent.futures.as_completed(futures), total=len(theorems)):
                try:
                    res = future.result()
                    for entry in res:
                        f.write(json.dumps(entry) + "\n")
                    all_results_count += len(res)
                    f.flush()
                except Exception as e:
                    print(f"Error: {e}")

    print(f"Done! Created {all_results_count} training examples.")
    print(f"Dataset saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
