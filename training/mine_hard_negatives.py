import json, torch, random, os
from tqdm import tqdm
from prooffilter.lightweight_dual_encoder import LightweightFilterTransformer, DataEncoder

# CONFIG
MODEL_V5 = "models/massive_neural_filter.pth"
VOCAB_FILE = "models/universal_vocab.json"
APRIL_LME = "datasets/april/lme_train.jsonl"
OUTPUT_FILE = "datasets/april/hard_negatives_april.json"
THRESHOLD = 0.4 # Consider it "Hard" if model gives it > 0.4 even if it's wrong

device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

def mine_hard_negatives():
    with open(VOCAB_FILE) as f: vocab = json.load(f)
    encoder = DataEncoder(vocab)
    model = LightweightFilterTransformer(len(vocab)).to(device)
    model.load_state_dict(torch.load(MODEL_V5, map_location=device))
    model.eval()
    
    hard_pairs = []
    print(f"⛏️ Mining Hard Negatives from APRIL (Threshold: {THRESHOLD})...")
    
    with open(APRIL_LME, 'r') as f:
        # Limited to first 5000 for speed
        lines = f.readlines()[:5000]
        for line in tqdm(lines):
            entry = json.loads(line)
            context = entry["state_at_error"]
            wrong_tactic = entry["line_at_error"]
            correct_tactic = entry["correct_proof"].split('by')[-1].strip()
            
            # Predict only for negative
            ids, seg = encoder.encode(context, wrong_tactic)
            with torch.no_grad():
                score = torch.sigmoid(model(ids.to(device), seg.to(device))).item()
            
            if score > THRESHOLD:
                hard_pairs.append({
                    "context": context,
                    "positive": correct_tactic,
                    "negative": wrong_tactic,
                    "v5_score": score
                })
    
    with open(OUTPUT_FILE, 'w') as f:
        json.dump(hard_pairs, f, indent=2)
    print(f"✅ Mined {len(hard_pairs)} hard negative pairs into {OUTPUT_FILE}")

if __name__ == "__main__":
    mine_hard_negatives()
