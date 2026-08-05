import json
import re

# Load ALL extracted theorems
sources = {
    "Algebra": "algebra_theorems_source.json",
    "Logic": "logic_theorems_raw.json",
    "Data/Nat": "data_nat_theorems.json",
    "Data/List": "data_list_theorems.json",
    "Data/Int": "data_int_theorems.json",
    "Data/Fin": "data_fin_theorems.json",
    "Data/Bool": "data_bool_theorems.json",
    "Combinatorics": "combinatorics_theorems.json",
}

all_theorems = []
raw_stats = {}

for area, filename in sources.items():
    try:
        with open(filename, 'r') as f:
            theorems = json.load(f)
            raw_stats[area] = len(theorems)
            all_theorems.extend(theorems)
            print(f"Loaded {len(theorems):4d} from {area}")
    except FileNotFoundError:
        print(f"Warning: {filename} not found, skipping {area}")
        raw_stats[area] = 0

print(f"\n{'='*60}")
print(f"Total raw theorems: {len(all_theorems)}")
print(f"{'='*60}")

# Apply MORE LENIENT filtering to maximize dataset size
clean_theorems = []

for thm in all_theorems:
    stmt = thm['stmt'].strip()
    gold = thm['gold']
    
    # Heuristic 1: Skip ONLY if completely unnamed
    if stmt == "∀ :" or stmt.startswith("∀ : "):
        continue
        
    # Heuristic 2: Must have SOME content
    if len(stmt) < 10:
        continue
        
    # Heuristic 3: Very lenient binding check - just needs ∀ or basic structure
    has_structure = (
        stmt.startswith("∀") or
        "→" in stmt or
        "=" in stmt or
        "↔" in stmt or
        "<" in stmt or
        "≤" in stmt
    )
    
    if not has_structure:
        continue

    # Heuristic 4: Proof length - VERY lenient (1-20 tactics)
    if not (1 <= len(gold) <= 20):
        continue
        
    clean_theorems.append(thm)

print(f"After lenient filtering: {len(clean_theorems)} theorems")

# Remove duplicates by name
seen_names = set()
unique_theorems = []
for thm in clean_theorems:
    if thm['name'] not in seen_names:
        seen_names.add(thm['name'])
        unique_theorems.append(thm)

print(f"After deduplication: {len(unique_theorems)} unique theorems")

# Save final dataset
OUTPUT_FILE = "mathlib_dataset_final.json"
with open(OUTPUT_FILE, 'w') as f:
    json.dump(unique_theorems, f, indent=2)

print(f"\n{'='*60}")
print("✅ FINAL DATASET")
print(f"{'='*60}")
print(f"Total theorems: {len(unique_theorems)}")
print(f"Saved to: {OUTPUT_FILE}")
print(f"\nBreakdown by source:")
for area, count in raw_stats.items():
    print(f"  {area}: {count} raw")

# Statistics
tactic_counts = [len(t['gold']) for t in unique_theorems]
print(f"\nTactic statistics:")
print(f"  Min: {min(tactic_counts)}")
print(f"  Max: {max(tactic_counts)}")
print(f"  Avg: {sum(tactic_counts)/len(tactic_counts):.1f}")

print(f"\n=== Sample Theorems ===")
import random
sample = random.sample(unique_theorems, min(10, len(unique_theorems)))
for t in sample:
    print(f"\n{t['name']} ({len(t['gold'])} tactics)")
    print(f"  {t['stmt'][:100]}...")
