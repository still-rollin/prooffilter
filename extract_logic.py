import re
import json
import glob

REPO_ROOT = "/Users/ayaansiddiqui/.cache/lean_dojo/leanprover-community-mathlib4-9837ca9d65d9de6fad1ef4381750ca688774e608/mathlib4_d"
SOURCE_DIR = f"{REPO_ROOT}/Mathlib/Logic"
OUTPUT_FILE = "logic_theorems_raw.json"

def get_all_lean_files():
    # Recursively find .lean files
    return glob.glob(f"{SOURCE_DIR}/**/*.lean", recursive=True)

def parse_lean_file(path):
    try:
        with open(path, 'r') as f:
            content = f.read()
    except:
        return []

    theorems = []
    lines = content.split('\n')
    
    current_thm = None
    in_proof = False
    proof_lines = []
    
    for i, line in enumerate(lines):
        line_stripped = line.strip()
        
        # Start of a theorem
        match = re.search(r"^(theorem|lemma)\s+([\w\.]+)\s+(.*?)\s*:=\s*by", line_stripped)
        if match:
            # If we were processing one, save it
            if current_thm:
                current_thm['gold'] = _clean_tactics(proof_lines)
                if current_thm['gold']:
                    theorems.append(current_thm)
            
            name = match.group(2)
            stmt = match.group(3)
            
            current_thm = {
                "name": name,
                "stmt": f"∀ {stmt}",
                "gold": []
            }
            proof_lines = []
            
            # Check if there are tactics on the same line
            rest = line_stripped[match.end():].strip()
            if rest:
                proof_lines.append(rest)
            
            in_proof = True
            continue
            
        if in_proof:
            # End of proof heuristics
            if not line_stripped:
                in_proof = False
            elif re.match(r"^(end|section|theorem|lemma|def|instance|class|structure|inductive|@\[)", line_stripped):
                in_proof = False
                
                if current_thm:
                    current_thm['gold'] = _clean_tactics(proof_lines)
                    if current_thm['gold']:
                        theorems.append(current_thm)
                    current_thm = None
            else:
                proof_lines.append(line_stripped)

    # Last one
    if current_thm:
         current_thm['gold'] = _clean_tactics(proof_lines)
         if current_thm['gold']:
             theorems.append(current_thm)

    return theorems

def _clean_tactics(lines):
    # Flatten lines and split by ;
    full_text = " ".join(lines)
    # Remove comments
    full_text = re.sub(r"--.*", "", full_text)
    full_text = re.sub(r"/-.*?-/", "", full_text, flags=re.DOTALL)
    
    parts = full_text.split(';')
    tactics = [p.strip() for p in parts if p.strip()]
    return tactics

files = get_all_lean_files()
print(f"Found {len(files)} source files in {SOURCE_DIR}")

all_theorems = []
for fpath in files:
    all_theorems.extend(parse_lean_file(fpath))

print(f"Extracted {len(all_theorems)} theorems from source.")

# Filter for reasonable proof length (2-20 tactics)
filtered = [t for t in all_theorems if 2 <= len(t['gold']) <= 20]
print(f"Retained {len(filtered)} usable theorems (2-20 tactics).")

# Save raw extraction
with open(OUTPUT_FILE, 'w') as f:
    json.dump(filtered, f, indent=2)

print(f"\nSaved to {OUTPUT_FILE}")

# Print sample
print("\n=== Sample Theorems ===")
for t in filtered[:10]:
    print(f"\nName: {t['name']}")
    print(f"Statement: {t['stmt'][:100]}...")
    print(f"Tactics ({len(t['gold'])}): {t['gold'][:3]}")
