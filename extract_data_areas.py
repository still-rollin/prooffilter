import re
import json
import glob

REPO_ROOT = "/Users/ayaansiddiqui/.cache/lean_dojo/leanprover-community-mathlib4-9837ca9d65d9de6fad1ef4381750ca688774e608/mathlib4_d"

# Extract from multiple areas
AREAS = {
    "Data/Nat": "data_nat_theorems.json",
    "Data/List": "data_list_theorems.json", 
    "Data/Int": "data_int_theorems.json",
}

def get_all_lean_files(source_dir):
    return glob.glob(f"{source_dir}/**/*.lean", recursive=True)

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
            
            rest = line_stripped[match.end():].strip()
            if rest:
                proof_lines.append(rest)
            
            in_proof = True
            continue
            
        if in_proof:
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

    if current_thm:
         current_thm['gold'] = _clean_tactics(proof_lines)
         if current_thm['gold']:
             theorems.append(current_thm)

    return theorems

def _clean_tactics(lines):
    full_text = " ".join(lines)
    full_text = re.sub(r"--.*", "", full_text)
    full_text = re.sub(r"/-.*?-/", "", full_text, flags=re.DOTALL)
    
    parts = full_text.split(';')
    tactics = [p.strip() for p in parts if p.strip()]
    return tactics

# Extract from each area
all_results = {}
for area, output_file in AREAS.items():
    source_dir = f"{REPO_ROOT}/Mathlib/{area}"
    print(f"\n{'='*60}")
    print(f"Extracting from: {area}")
    print(f"{'='*60}")
    
    files = get_all_lean_files(source_dir)
    print(f"Found {len(files)} source files")
    
    all_theorems = []
    for fpath in files:
        all_theorems.extend(parse_lean_file(fpath))
    
    print(f"Extracted {len(all_theorems)} raw theorems")
    
    # Filter for reasonable proof length (2-20 tactics)
    filtered = [t for t in all_theorems if 2 <= len(t['gold']) <= 20]
    print(f"Retained {len(filtered)} theorems (2-20 tactics)")
    
    # Save
    with open(output_file, 'w') as f:
        json.dump(filtered, f, indent=2)
    
    all_results[area] = len(filtered)
    
    # Show sample
    print(f"\nSample theorems:")
    for t in filtered[:3]:
        print(f"  - {t['name']}: {len(t['gold'])} tactics")

print(f"\n{'='*60}")
print("SUMMARY")
print(f"{'='*60}")
for area, count in all_results.items():
    print(f"{area}: {count} theorems")
print(f"TOTAL: {sum(all_results.values())} theorems")
