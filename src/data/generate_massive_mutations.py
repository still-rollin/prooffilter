import json
import random
import multiprocessing
from tqdm import tqdm

# --- CONFIGURATION ---
INPUT_FILE = "mathlib_massive_all.json"
OUTPUT_FILE = "dataset_massive_training.jsonl"
MUTATIONS_PER_THEOREM = 5  # Keeping it manageable (500k samples total)
NUM_WORKERS = 8  # Adjust based on your CPU cores

# Extended Vocab (Same as used in MiniF2F Work)
VOCAB = [
    # Logic
    "intro", "intros", "exact", "apply", "have", "let", "assumption", 
    "trivial", "exfalso", "contradiction", 
    # Simplification
    "simp", "simp_all", "dsimp", "rw", "rewrite", "rfl", "refl", 
    "ring", "ring_nf", "field_simp", "norm_num", "norm_cast",
    # Structure
    "cases", "rcases", "induction", "constructor", "split", 
    "left", "right", "exists", "use", "refine",
    # Solvers
    "linarith", "nlinarith", "polyrith", "linear_combination",
    "gcongr", "positivity", "decide",
    # Misc
    "specialize", "clear", "subst", "rename_i", "repeat", "all_goals"
]

MUTATION_OPS = ["delete", "swap", "replace", "truncate"]

def mutate_proof(proof_steps):
    """
    Mutate a list of proof steps (from JSON).
    """
    if not proof_steps: return None, "empty"
    
    # Extract just the tactic strings
    steps = [s['tactic'] for s in proof_steps]
    
    op = random.choice(MUTATION_OPS)
    
    try:
        if op == "delete":
            if len(steps) < 2: return None, "too_short"
            idx = random.randint(0, len(steps)-1)
            steps.pop(idx)
            return "\n".join(steps), "delete"
            
        elif op == "swap":
            if len(steps) < 2: return None, "too_short"
            idx1, idx2 = random.sample(range(len(steps)), 2)
            steps[idx1], steps[idx2] = steps[idx2], steps[idx1]
            return "\n".join(steps), "swap"
            
        elif op == "replace":
            idx = random.randint(0, len(steps)-1)
            new_tactic = random.choice(VOCAB)
            steps[idx] = new_tactic  # Simple replacement
            return "\n".join(steps), "replace"
            
        elif op == "truncate":
            if len(steps) < 2: return None, "too_short"
            idx = random.randint(1, len(steps)-1)
            steps = steps[:idx]
            return "\n".join(steps), "truncate"
            
    except:
        return None, "error"
        
    return None, "failed"

def process_theorem(thm):
    """
    Worker function to process a single theorem.
    Returns a list of samples (1 valid + N invalid).
    """
    samples = []
    
    # Reconstruct original proof string
    original_steps = [s['tactic'] for s in thm['proof_steps']]
    original_proof = "\n".join(original_steps)
    
    # 1. Valid Sample
    samples.append({
        "statement": thm['statement'],
        "proof": original_proof,
        "label": 1,
        "origin": "mathlib_gold",
        "theorem_name": thm['theorem_name']
    })
    
    # 2. Invalid Samples (Mutations)
    generated = set()
    attempts = 0
    
    while len(generated) < MUTATIONS_PER_THEOREM and attempts < (MUTATIONS_PER_THEOREM * 5):
        attempts += 1
        mutated_proof, op = mutate_proof(thm['proof_steps'])
        
        if mutated_proof and mutated_proof != original_proof and mutated_proof not in generated:
            generated.add(mutated_proof)
            samples.append({
                "statement": thm['statement'],
                "proof": mutated_proof,
                "label": 0,
                "origin": f"mutation_{op}",
                "theorem_name": thm['theorem_name']
            })
            
    return samples

def main():
    print(f"Loading {INPUT_FILE}...")
    try:
        # Crucial fix: encoding='utf-8'
        with open(INPUT_FILE, 'r', encoding='utf-8') as f:
            theorems = json.load(f)
    except FileNotFoundError:
        print("Input file not found. Waiting for extraction...")
        return
    except UnicodeDecodeError:
        print("Error: Unicode decoding failed! Ensure input file was saved as UTF-8.")
        return

    print(f"Loaded {len(theorems)} verified theorems.")
    print(f"Generating {MUTATIONS_PER_THEOREM} mutations per theorem using {NUM_WORKERS} workers...")
    
    all_samples = []
    
    # Use Multiprocessing Pool
    with multiprocessing.Pool(processes=NUM_WORKERS) as pool:
        # Use tqdm to show progress
        results = list(tqdm(pool.imap(process_theorem, theorems), total=len(theorems)))
        
    # Flatten results
    for res in results:
        all_samples.extend(res)
        
    print(f"\nGenerated {len(all_samples)} total samples.")
    print(f"Saving to {OUTPUT_FILE}...")
    
    # Crucial fix: encoding='utf-8', ensure_ascii=False
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        for s in all_samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
            
    print("DONE! Massive dataset ready (Unicode Safe).")

if __name__ == "__main__":
    main()
