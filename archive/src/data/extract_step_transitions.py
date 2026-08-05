import json
import random
import os
import re
from tqdm import tqdm

# --- CONFIG ---
RAW_DATA_PATH = "data/raw/mathlib_massive_all.json"
OUTPUT_PATH = "data/processed/dataset_step_v2.jsonl"
NEGATIVES_PER_STEP = 3
MAX_STEPS = 500000 # Safety limit

def get_identifiers(text):
    """Simple regex to find potential identifiers like h1, a, x, lemma_name."""
    return re.findall(r'\b[a-zA-Z_\u03b1-\u03c9][a-zA-Z0-9_\u03b1-\u03c9\']*\b', text)

def mutate_hallucination(tactic):
    """Replaces a random identifier with a hallucinated one."""
    ids = get_identifiers(tactic)
    if not ids:
        return tactic + " fake_id"
    target = random.choice(ids)
    fake = target + "_hallucinated_" + str(random.randint(10, 99))
    return tactic.replace(target, fake)

def run_extraction():
    print(f"Loading {RAW_DATA_PATH}...")
    with open(RAW_DATA_PATH, 'r') as f:
        all_theorems = json.load(f)
    
    print(f"Loaded {len(all_theorems)} theorems.")
    
    # Pre-index theorems by domain (file path prefix) for cross-domain distractors
    domain_map = {}
    all_tactics = []
    for thm in all_theorems:
        domain = thm.get('file_path', 'unknown').split('/')[0]
        if domain not in domain_map: domain_map[domain] = []
        domain_map[domain].append(thm)
        for step in thm.get('proof_steps', []):
            all_tactics.append(step['tactic'])

    processed_count = 0
    
    with open(OUTPUT_PATH, 'w') as out_f:
        for thm in tqdm(all_theorems, desc="Extracting steps"):
            steps = thm.get('proof_steps', [])
            dom = thm.get('file_path', 'unknown').split('/')[0]
            
            for i, step in enumerate(steps):
                state = step['state_before']
                gold_tactic = step['tactic']
                
                # 1. Positive Sample
                pos_entry = {
                    "state": state,
                    "tactic": gold_tactic,
                    "label": 1.0,
                    "type": "gold",
                    "theorem": thm['theorem_name']
                }
                out_f.write(json.dumps(pos_entry) + "\n")
                
                # 2. Negatives
                
                # Type A: Hallucination
                neg_halluc = mutate_hallucination(gold_tactic)
                out_f.write(json.dumps({
                    "state": state, "tactic": neg_halluc, 
                    "label": 0.0, "type": "neg_halluc", "theorem": thm['theorem_name']
                }) + "\n")
                
                # Type B: In-Proof Distractor (Wrong step in same proof)
                if len(steps) > 1:
                    other_idx = random.choice([j for j in range(len(steps)) if j != i])
                    wrong_step_tac = steps[other_idx]['tactic']
                    out_f.write(json.dumps({
                        "state": state, "tactic": wrong_step_tac, 
                        "label": 0.0, "type": "neg_permute", "theorem": thm['theorem_name']
                    }) + "\n")
                
                # Type C: Cross-Domain Distractor
                # find a domain that isn't this one
                all_domains = list(domain_map.keys())
                if len(all_domains) > 1:
                    other_dom = random.choice([d for d in all_domains if d != dom])
                    other_thm = random.choice(domain_map[other_dom])
                    if other_thm['proof_steps']:
                        cross_tac = random.choice(other_thm['proof_steps'])['tactic']
                        out_f.write(json.dumps({
                            "state": state, "tactic": cross_tac, 
                            "label": 0.0, "type": "neg_ood", "theorem": thm['theorem_name']
                        }) + "\n")
                
                processed_count += 1
                if processed_count >= MAX_STEPS:
                    print(f"Reached cap of {MAX_STEPS} steps.")
                    return

    print(f"Done! Step-level dataset saved to {OUTPUT_PATH}")

if __name__ == "__main__":
    run_extraction()
