import json
import re

INPUT_FILE = "algebra_theorems_source.json"
OUTPUT_FILE = "algebra_dataset_clean.json"

with open(INPUT_FILE, 'r') as f:
    theorems = json.load(f)

print(f"Starting with {len(theorems)} theorems.")

clean_theorems = []

for thm in theorems:
    stmt = thm['stmt'].strip()
    gold = thm['gold']
    
    # Heuristic 1: Skip if unnamed parameters (e.g. "∀ : ...")
    if stmt.startswith("∀ :"):
        continue
        
    # Heuristic 2: Must be a universal quantification or function type
    if not (stmt.startswith("∀") or "→" in stmt or "=" in stmt):
        continue
        
    # Heuristic 3: Filter out complex typeclass brackets that assume context variables
    # e.g. "∀ [IsDomain R]" without "R" being defined in the statement
    # This is hard to check perfectly, but we can prefer statements that introduce variables.
    
    # We prioritize statements that look like "∀ (a b : G)..."
    if not re.search(r"∀\s*[\(\{]", stmt):
        # skips "∀ [Group G]..."
        continue

    # Heuristic 4: Proof length (Goldilocks zone)
    if not (2 <= len(gold) <= 20):
        continue
        
    clean_theorems.append(thm)

print(f"filtered down to {len(clean_theorems)} clean theorems.")

# Pick 100
final_set = clean_theorems[:100]

with open(OUTPUT_FILE, 'w') as f:
    json.dump(final_set, f, indent=2)

print("\nSample clean theorems:")
for t in final_set[:5]:
    print(f"\nName: {t['name']}")
    print(f"Stmt: {t['stmt']}")
    print(f"Proof: {t['gold']}")
