import re
import json

import glob

REPO_ROOT = "/Users/ayaansiddiqui/.cache/lean_dojo/leanprover-community-mathlib4-9837ca9d65d9de6fad1ef4381750ca688774e608/mathlib4_d"
SOURCE_DIR = f"{REPO_ROOT}/Mathlib/Algebra"
OUTPUT_FILE = "algebra_theorems_source.json"

def get_all_lean_files():
    # Recursively find .lean files
    return glob.glob(f"{SOURCE_DIR}/**/*.lean", recursive=True)

def parse_lean_file(path):
    try:
        with open(path, 'r') as f:
            content = f.read()
    except:
        return []

    # Regex to capture simple theorems/lemmas with 'by' proofs
    # ... (same logic)
    theorems = []
    lines = content.split('\n')
    
    current_thm = None
    in_proof = False
    proof_lines = []
    
    for i, line in enumerate(lines):
        line = line.strip()
        # ... (rest of parsing logic) ...
        
        # Start of a theorem
        match = re.search(r"^(theorem|lemma)\s+([\w\.]+)\s+(.*?)\s*:=\s*by", line)
        if match:
            # If we were processing one, save it
            if current_thm:
                current_thm['gold'] = _clean_tactics(proof_lines)
                if current_thm['gold']: # only save if we got tactics
                    theorems.append(current_thm)
            
            name = match.group(2)
            stmt = match.group(3) # This is usually args + type. A simplification.
            
            # Refine statement to be "∀ ...., type" roughly
            # Since we can't fully parse Lean params without a parser, we will use the raw signature
            
            current_thm = {
                "name": name,
                "stmt": _construct_stmt(stmt),
                "gold": []
            }
            proof_lines = []
            
            # Check if there are tactics on the same line
            rest = line[match.end():].strip()
            if rest:
                proof_lines.append(rest)
            
            in_proof = True
            continue
            
        if in_proof:
            # Heuristic end of proof: 
            # Empty line, or line starting with "end", "section", "theorem", "lemma", "@["
            if not line:
                in_proof = False # End of block
            elif re.match(r"^(end|section|theorem|lemma|def|instance|class|structure|inductive|@\[)", line):
                in_proof = False
                # Re-process this line if it's a new declaration? 
                # For simplicity, we just assume end of previous proof.
                
                # If we were processing one, save it
                if current_thm:
                    current_thm['gold'] = _clean_tactics(proof_lines)
                    if current_thm['gold']:
                        theorems.append(current_thm)
                    current_thm = None
            else:
                proof_lines.append(line)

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

def _construct_stmt(sig):
    # Very rough approximation: ensure it looks like a statement
    return f"∀ {sig}"


files = get_all_lean_files()
print(f"Found {len(files)} source files in {SOURCE_DIR}")

all_theorems = []
for fpath in files:
    all_theorems.extend(parse_lean_file(fpath))

print(f"Extracted {len(all_theorems)} theorems from source.")

# Filter for good ones (2-20 tactics)
filtered = [t for t in all_theorems if 2 <= len(t['gold']) <= 20]
print(f"Retained {len(filtered)} usable theorems.")

# Save
with open(OUTPUT_FILE, 'w') as f:
    json.dump(filtered, f, indent=2)

# Print sample
for t in filtered[:10]:
    print(f"\nName: {t['name']}")
    print(f"Statement: {t['stmt']}")
    print(f"Gold: {t['gold']}")
