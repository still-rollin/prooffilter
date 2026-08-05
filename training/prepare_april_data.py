import json, os, random, torch
from tqdm import tqdm

def prepare_april_contrastive_dataset(lme_path, tme_path, output_path, limit=20000):
    print(f"🚀 Preparing Contrastive Dataset from APRIL (Limit: {limit})...")
    data = []
    
    # Process LME (Line Mutation Errors)
    with open(lme_path, 'r') as f:
        for line in tqdm(f, total=limit//2):
            if len(data) >= limit//2: break
            entry = json.loads(line)
            # Use 'state_at_error' as context, 'correct_proof' slice as positive, 'line_at_error' as negative
            data.append({
                "context": entry["state_at_error"],
                "positive": entry["correct_proof"].split('by')[-1].strip(), # Simplistic tactic extraction
                "negative": entry["line_at_error"].strip(),
                "error_msg": entry["error"]
            })
            
    # Process TME (Tactic Mutation Errors)
    with open(tme_path, 'r') as f:
        for line in tqdm(f, total=limit//2):
            if len(data) >= limit: break
            entry = json.loads(line)
            data.append({
                "context": entry["state_at_error"],
                "positive": entry["correct_proof"].split('by')[-1].strip(),
                "negative": entry["line_at_error"].strip(),
                "error_msg": entry["error"]
            })
            
    random.shuffle(data)
    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)
    print(f"✅ Saved {len(data)} contrastive pairs to {output_path}")

if __name__ == "__main__":
    prepare_april_contrastive_dataset(
        "datasets/april/lme_train.jsonl",
        "datasets/april/tme_train.jsonl",
        "datasets/april/contrastive_april.json"
    )
