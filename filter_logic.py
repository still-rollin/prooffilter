import json
import re

INPUT_FILE = "logic_theorems_raw.json"
OUTPUT_FILE = "logic_dataset_clean.json"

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
    if not (stmt.startswith("∀") or "→" in stmt or "=" in stmt or "↔" in stmt):
        continue
        
    # Heuristic 3: Prefer statements with explicit variable binding
    # Logic theorems often use (P Q : Prop) which is good
    # Skip if it looks like it needs implicit context
    
    # We prioritize statements that look like "∀ (a b : G)..." or "∀ P Q : Prop"
    if not re.search(r"∀\s*[\(\{]", stmt) and not re.search(r"∀\s+\w+\s+\w+\s*:", stmt):
        # Skip if no clear variable binding
        continue

    # Heuristic 4: Proof length (already filtered to 2-20)
    if not (2 <= len(gold) <= 20):
        continue
        
    clean_theorems.append(thm)

print(f"Filtered down to {len(clean_theorems)} clean theorems.")

# Save all clean theorems
with open(OUTPUT_FILE, 'w') as f:
    json.dump(clean_theorems, f, indent=2)

print(f"Saved to {OUTPUT_FILE}")

# Show statistics
print("\n=== Statistics ===")
print(f"Total theorems: {len(clean_theorems)}")
print(f"Avg tactics per theorem: {sum(len(t['gold']) for t in clean_theorems) / len(clean_theorems):.1f}")

print("\n=== Sample Clean Theorems ===")
for t in clean_theorems[:10]:
    print(f"\nName: {t['name']}")
    print(f"Stmt: {t['stmt']}")
    print(f"Proof: {t['gold']}")
