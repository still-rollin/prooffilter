import json
import random
from tqdm import tqdm

# --- CONFIGURATION ---
INPUT_FILE = "minif2f_formatted.json"
OUTPUT_FILE = "minif2f_mutations.jsonl"
MUTATIONS_PER_THEOREM = 50

# Extended Vocabulary including MiniF2F specifics + Standard Mathlib
VOCAB = {
    # Standard Lean tactics
    "intro", "intros", "exact", "apply", "rw", "rewrite", "simp", "simp_all", 
    "dsimp", "rfl", "refl", "rintro", "cases", "rcases", "induction", 
    "contradiction", "by_contra", "push_neg", "exfalso", "trivial",
    "assumption", "have", "let", "calc", "congr", "convert",
    "left", "right", "constructor", "split", "exists", "use",
    "ring", "ring_nf", "field_simp", "norm_num", "norm_cast",
    "linarith", "nlinarith", "polyrith", "linear_combination",
    "gcongr", "positivity", "refine", "specialize", "wlog",
    "symm", "trans", "subst", "clear", "rename_i"
}

MUTATION_OPS = ["delete", "swap", "replace", "truncate"]

def mutate_proof(proof_str):
    # Split by newlines or semicolons to get steps
    # Using a simple split for now; robust parsing is harder without Lean AST
    steps = [s.strip() for s in proof_str.replace(';', '\n').split('\n') if s.strip()]
    
    if not steps:
        return None, "empty"

    op = random.choice(MUTATION_OPS)
    
    try:
        if op == "delete":
            if len(steps) < 2: return None, "too_short"
            idx = random.randint(0, len(steps)-1)
            new_steps = steps[:idx] + steps[idx+1:]
            return "\n".join(new_steps), "delete"
            
        elif op == "swap":
            if len(steps) < 2: return None, "too_short"
            idx1, idx2 = random.sample(range(len(steps)), 2)
            steps[idx1], steps[idx2] = steps[idx2], steps[idx1]
            return "\n".join(steps), "swap"
            
        elif op == "replace":
            idx = random.randint(0, len(steps)-1)
            # Pick a tactic from vocabulary
            new_tactic = random.choice(list(VOCAB))
            # simplified replacement (in reality we'd want arguments too)
            # here we just replace the step with a generic tactic or try to keep args
            # heuristic: replace the tactic word but keep arguments? 
            # OR completely replace with a random tactic
            # Let's try replacing the start of the tactic if possible
            existing = steps[idx].split(' ')
            if len(existing) > 1:
                # Keep args, change tactic
                steps[idx] = f"{new_tactic} {' '.join(existing[1:])}"
            else:
                # Just replace entirely
                steps[idx] = new_tactic
            return "\n".join(steps), "replace"
            
        elif op == "truncate":
            if len(steps) < 2: return None, "too_short"
            # Cut off the proof at a random point
            idx = random.randint(1, len(steps)-1)
            new_steps = steps[:idx]
            return "\n".join(new_steps), "truncate"
            
    except Exception:
        return None, "error"
        
    return None, "failed"

def main():
    print(f"Loading {INPUT_FILE}...")
    try:
        with open(INPUT_FILE, 'r') as f:
            theorems = json.load(f)
    except FileNotFoundError:
        print(f"Error: {INPUT_FILE} not found!")
        return

    print(f"Loaded {len(theorems)} theorems.")
    print(f"Generating {MUTATIONS_PER_THEOREM} mutations per theorem...")
    print(f"Total target: {len(theorems) * (MUTATIONS_PER_THEOREM + 1)} samples.")

    samples = []
    
    for thm in tqdm(theorems):
        # 1. Add Original (Gold) Proof -> Label 1
        samples.append({
            "statement": thm['statement'],
            "proof": thm['proof'],
            "label": 1,
            "origin": "gold",
            "theorem_name": thm['name']
        })
        
        # 2. Generate Mutations -> Label 0
        generated = set()
        attempts = 0
        max_attempts = MUTATIONS_PER_THEOREM * 5 # Allow retries
        
        while len(generated) < MUTATIONS_PER_THEOREM and attempts < max_attempts:
            attempts += 1
            mutated_proof, op_type = mutate_proof(thm['proof'])
            
            if mutated_proof and mutated_proof != thm['proof'] and mutated_proof not in generated:
                generated.add(mutated_proof)
                samples.append({
                    "statement": thm['statement'],
                    "proof": mutated_proof,
                    "label": 0,
                    "origin": f"mutation_{op_type}",
                    "theorem_name": thm['name']
                })
        
        # If we couldn't generate 50 unique ones (short proofs), duplicates are allowed
        # for training volume, or padding with existing ones?
        # For now, let's just proceed with what we got.

    print(f"Generated {len(samples)} total samples.")
    print(f"Saving to {OUTPUT_FILE}...")
    
    with open(OUTPUT_FILE, 'w') as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
            
    print("Done!")

if __name__ == "__main__":
    main()
