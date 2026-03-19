import json
import re

def extract_tactics(proof_str):
    # Split by newlines and semicolons, trim whitespace
    lines = re.split(r'[;\n]', proof_str)
    tactics = []
    for line in lines:
        line = line.strip()
        if not line: continue
        
        # Simple heuristic to get the tactic name (first word)
        # This covers cases like "rw [h]", "apply lemma", "simp", "linarith"
        # It's not perfect but good for vocab checking
        tactic_name = line.split(' ')[0]
        
        # Clean up some common punctuation/brackets if attached
        tactic_name = tactic_name.split('[')[0]
        tactic_name = tactic_name.strip()
        
        if tactic_name:
            tactics.append(tactic_name)
    return tactics

def analyze_minif2f_vocab(filename):
    with open(filename, 'r') as f:
        data = json.load(f)
    
    unique_tactics = set()
    total_proofs = 0
    
    print(f"Analyzing {len(data)} proofs from {filename}...\n")
    
    for item in data:
        proof = item.get('proof', '')
        if not proof: continue
        
        found = extract_tactics(proof)
        unique_tactics.update(found)
        total_proofs += 1

    print("-" * 40)
    print(f"Found {len(unique_tactics)} unique tactic starts:")
    print("-" * 40)
    for t in sorted(unique_tactics):
        print(f"  - {t}")
    print("-" * 40)

if __name__ == "__main__":
    analyze_minif2f_vocab("minif2f_formatted.json")
