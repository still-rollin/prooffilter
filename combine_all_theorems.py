import json
import re

# Load all extracted theorems
sources = {
    "Algebra": "algebra_theorems_source.json",
    "Logic": "logic_theorems_raw.json",
    "Data/Nat": "data_nat_theorems.json",
    "Data/List": "data_list_theorems.json",
    "Data/Int": "data_int_theorems.json",
}

all_theorems = []
stats = {}

for area, filename in sources.items():
    try:
        with open(filename, 'r') as f:
            theorems = json.load(f)
            stats[area] = {"raw": len(theorems), "clean": 0}
            all_theorems.extend(theorems)
    except FileNotFoundError:
        print(f"Warning: {filename} not found, skipping {area}")
        stats[area] = {"raw": 0, "clean": 0}

print(f"Loaded {len(all_theorems)} total theorems from all sources")

# Apply heuristic filtering
clean_theorems = []

for thm in all_theorems:
    stmt = thm['stmt'].strip()
    gold = thm['gold']
    
    # Heuristic 1: Skip if unnamed parameters
    if stmt.startswith("∀ :"):
        continue
        
    # Heuristic 2: Must have some structure
    if not (stmt.startswith("∀") or "→" in stmt or "=" in stmt or "↔" in stmt):
        continue
        
    # Heuristic 3: Prefer explicit variable binding OR simple statements
    # More lenient than before - allow "∀ n m : Nat" style
    has_binding = (
        re.search(r"∀\s*[\(\{]", stmt) or  # ∀ (x : T) or ∀ {x : T}
        re.search(r"∀\s+\w+\s+\w+\s*:", stmt) or  # ∀ n m : Nat
        re.search(r"∀\s+\w+\s*:", stmt)  # ∀ n : Nat
    )
    
    if not has_binding:
        continue

    # Heuristic 4: Proof length (already filtered to 2-20)
    if not (2 <= len(gold) <= 20):
        continue
        
    clean_theorems.append(thm)

print(f"After filtering: {len(clean_theorems)} clean theorems")

# Save combined dataset
OUTPUT_FILE = "mathlib_dataset_combined.json"
with open(OUTPUT_FILE, 'w') as f:
    json.dump(clean_theorems, f, indent=2)

print(f"\n{'='*60}")
print("FINAL DATASET STATISTICS")
print(f"{'='*60}")
print(f"Total theorems: {len(clean_theorems)}")
print(f"Saved to: {OUTPUT_FILE}")

# Show breakdown by area (approximate - we lost source info)
print("\n=== Sample Theorems ===")
for t in clean_theorems[:15]:
    print(f"\n{t['name']}")
    print(f"  Statement: {t['stmt'][:80]}...")
    print(f"  Tactics ({len(t['gold'])}): {t['gold'][:2]}")
