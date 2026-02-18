import json
import random
from typing import List
from tqdm import tqdm

# --- CONFIGURATION ---
DATASET_FILE = "mathlib_dataset_final.json"
OUTPUT_FILE = "dataset_mutation_mathlib_850.jsonl"
MUTATIONS_PER_THEOREM = 50

VOCAB = {"intro", "intros", "simp", "assumption", "cases", "constructor", "repeat", "rfl", "rw", "specialize", "apply", "left", "right", "trivial", "induction", "exact", "gcongr", "calc", "by_cases"}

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

def generate_mutations(gold: List[str], n: int) -> List[tuple]:
    """Generate n mutations. Returns list of (tactics, mutation_type)"""
    mutations = []
    
    mutation_funcs = [
        ("delete", mutate_delete),
        ("swap", mutate_swap),
        ("replace", mutate_replace),
        ("truncate", mutate_truncate)
    ]
    
    attempts = 0
    max_attempts = n * 10  # Prevent infinite loop
    
    while len(mutations) < n and attempts < max_attempts:
        m_name, m_func = random.choice(mutation_funcs)
        mutant = m_func(gold)
        
        # Skip if identical to gold or already generated
        if mutant != gold and mutant not in [m[0] for m in mutations]:
            mutations.append((mutant, m_name))
        
        attempts += 1
    
    return mutations

def main():
    with open(DATASET_FILE, 'r') as f:
        theorems = json.load(f)
    
    print(f"{'='*60}")
    print(f"MATHLIB MUTATION DATASET GENERATION (No Verification)")
    print(f"{'='*60}")
    print(f"Loaded {len(theorems)} theorems from {DATASET_FILE}")
    print(f"Mutations per theorem: {MUTATIONS_PER_THEOREM}")
    print(f"Output: {OUTPUT_FILE}")
    print(f"{'='*60}\n")
    print("NOTE: This version generates mutations WITHOUT Pantograph verification.")
    print("All mutations are labeled as 0 (invalid) by default.")
    print("Gold proofs are labeled as 1 (valid).\n")
    
    all_data = []
    
    for thm in tqdm(theorems, desc="Generating mutations"):
        stmt = thm["stmt"]
        gold = thm["gold"]
        name = thm["name"]
        
        # 1. Add gold proof (label=1, assumed valid)
        all_data.append({
            "theorem_name": name,
            "theorem_statement": stmt,
            "tactics": gold,
            "label": 1,  # Gold is valid
            "mutation_type": "gold"
        })
        
        # 2. Generate mutations (label=0, assumed invalid)
        mutations = generate_mutations(gold, MUTATIONS_PER_THEOREM)
        
        for mutant, m_type in mutations:
            all_data.append({
                "theorem_name": name,
                "theorem_statement": stmt,
                "tactics": mutant,
                "label": 0,  # Mutations assumed invalid
                "mutation_type": m_type
            })
    
    print(f"\n{'='*60}")
    print(f"Generated {len(all_data)} total samples")
    print(f"{'='*60}")
    
    # Statistics
    gold_count = sum(1 for x in all_data if x['mutation_type'] == 'gold')
    mutation_count = len(all_data) - gold_count
    
    print(f"Gold proofs: {gold_count}")
    print(f"Mutations: {mutation_count}")
    print(f"Avg mutations per theorem: {mutation_count / gold_count:.1f}")
    
    # Save
    with open(OUTPUT_FILE, 'w') as f:
        for item in all_data:
            f.write(json.dumps(item) + "\n")
    
    print(f"\n✅ Saved to {OUTPUT_FILE}")
    
    # Show sample
    print(f"\n{'='*60}")
    print("Sample entries:")
    print(f"{'='*60}")
    for item in all_data[:5]:
        print(f"\n{item['theorem_name']} ({item['mutation_type']})")
        print(f"  Label: {item['label']}")
        print(f"  Tactics: {item['tactics'][:3]}...")

if __name__ == "__main__":
    main()
