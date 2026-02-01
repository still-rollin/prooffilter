import re
import json
import glob

REPO_ROOT = "/Users/ayaansiddiqui/.cache/lean_dojo/leanprover-community-mathlib4-9837ca9d65d9de6fad1ef4381750ca688774e608/mathlib4_d"

# Add more areas to hit 500+
ADDITIONAL_AREAS = {
    "Data/Fin": "data_fin_theorems.json",
    "Data/Bool": "data_bool_theorems.json",
    "Combinatorics": "combinatorics_theorems.json",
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

all_results = {}
for area, output_file in ADDITIONAL_AREAS.items():
    source_dir = f"{REPO_ROOT}/Mathlib/{area}"
    print(f"\nExtracting from: {area}")
    
    files = get_all_lean_files(source_dir)
    print(f"  Files: {len(files)}")
    
    all_theorems = []
    for fpath in files:
        all_theorems.extend(parse_lean_file(fpath))
    
    print(f"  Raw: {len(all_theorems)}")
    
    # More lenient: 1-20 tactics (include simple ones too)
    filtered = [t for t in all_theorems if 1 <= len(t['gold']) <= 20]
    print(f"  Filtered: {len(filtered)}")
    
    with open(output_file, 'w') as f:
        json.dump(filtered, f, indent=2)
    
    all_results[area] = len(filtered)

print(f"\n{'='*60}")
print("NEW AREAS SUMMARY")
print(f"{'='*60}")
for area, count in all_results.items():
    print(f"{area}: {count} theorems")
print(f"NEW TOTAL: {sum(all_results.values())} theorems")
