import json, random, torch
from prooffilter.fast_symbolic_filter import fast_symbolic_filter
from prooffilter.lightweight_dual_encoder import LightweightFilterTransformer, DataEncoder as DualEncoder
from prooffilter.lightweight_cross_encoder import CrossEncoderFilterTransformer
from training.train_cross_massive import CrossDataEncoder

# Configuration
MASSIVE_FILE = "backend/raw/mathlib_massive_all.json"
VOCAB_FILE = "models/universal_vocab.json"
CHECKPOINT_DUAL = "models/massive_neural_filter.pth"
CHECKPOINT_CROSS = "models/cross_encoder_massive_65k.pth"
BATCH_SIZE = 1000
TAU = 0.21

device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

def run_large_eval():
    with open(VOCAB_FILE) as f: vocab = json.load(f)
    
    # 1. Load Dual Encoder (Old King)
    dual_model = LightweightFilterTransformer(vocab_size=len(vocab), embed_dim=128, num_heads=4, num_layers=2).to(device)
    dual_model.load_state_dict(torch.load(CHECKPOINT_DUAL, map_location=device, weights_only=True))
    dual_model.eval()
    dual_enc = DualEncoder(vocab, max_seq=128)
    
    # 2. Load Cross Encoder (New Challenger)
    cross_model = CrossEncoderFilterTransformer(vocab_size=len(vocab), num_layers=4).to(device)
    cross_model.load_state_dict(torch.load(CHECKPOINT_CROSS, map_location=device, weights_only=True))
    cross_model.eval()
    cross_enc = CrossDataEncoder(vocab, max_seq=256)
    
    # Load Evaluation Data
    with open(MASSIVE_FILE) as f: all_thms = json.load(f)
    random.seed(0)
    random.shuffle(all_thms)
    
    valid_test = [] # (state, tactic)
    halluc_test = [] 
    
    for thm in all_thms[:1000]: # Sample 1k for fast eval
        steps = thm.get("proof_steps", [])
        if not steps: continue
        
        # Valid Sample
        step = random.choice(steps)
        s, t = step.get("state_before"), step.get("tactic")
        if s and t and "⊢" in s:
            valid_test.append((s, t))
            
            # Mutation (Hallucination)
            bad_t = "apply " + t.split()[-1][::-1] if "apply" in t else t + " mutation"
            halluc_test.append((s, bad_t))

    print(f"\n🚀 STARTING HEAD-TO-HEAD EVALUATION (N={len(valid_test)}) | TAU={TAU}\n")
    
    results = {"dual": {"recall": 0, "halluc_blocked": 0}, "cross": {"recall": 0, "halluc_blocked": 0}}
    
    for s, t in valid_test:
        # Dual
        id_d, seg_d = dual_enc.encode(s, t)
        with torch.no_grad():
            score_d = torch.sigmoid(dual_model(id_d.to(device), seg_d.to(device))).item()
            if score_d > TAU: results["dual"]["recall"] += 1
            
        # Cross
        id_c, mask_c = cross_enc.encode(s, t)
        with torch.no_grad():
            score_c = torch.sigmoid(cross_model(id_c.unsqueeze(0).to(device), mask_c.unsqueeze(0).to(device))).item()
            if score_c > TAU: results["cross"]["recall"] += 1

    for s, t in halluc_test:
        # Dual
        id_d, seg_d = dual_enc.encode(s, t)
        with torch.no_grad():
            score_d = torch.sigmoid(dual_model(id_d.to(device), seg_d.to(device))).item()
            if score_d <= TAU: results["dual"]["halluc_blocked"] += 1
            
        # Cross
        id_c, mask_c = cross_enc.encode(s, t)
        with torch.no_grad():
            score_c = torch.sigmoid(cross_model(id_c.unsqueeze(0).to(device), mask_c.unsqueeze(0).to(device))).item()
            if score_c <= TAU: results["cross"]["halluc_blocked"] += 1

    n = len(valid_test)
    print("🏆 FINAL SCORECARD: CROSS-ENCODER vs DUAL-ENCODER\n")
    print(f"| Metric | Dual-Encoder (65k) | Cross-Encoder (65k) | Gain |")
    print(f"| :--- | :--- | :--- | :--- |")
    
    dr = (results["dual"]["recall"]/n)*100
    cr = (results["cross"]["recall"]/n)*100
    print(f"| **VALID RECALL** | {dr:.1f}% | **{cr:.1f}%** | **+{cr-dr:.1f}%** 🚀 |")
    
    dhB = (results["dual"]["halluc_blocked"]/n)*100
    chB = (results["cross"]["halluc_blocked"]/n)*100
    print(f"| **HALLUC BLOCK** | {dhB:.1f}% | **{chB:.1f}%** | **+{chB-dhB:.1f}%** |")
    
    print("\n[VERDICT]")
    if cr > dr:
        print(f"Cross-Encoder is significantly better at Recall by {cr-dr:.1f}%! Architecture change was successful.")
    else:
        print("Dual-Encoder is still holding its ground. Might need more layers for Cross-Encoder.")

if __name__ == "__main__":
    run_large_eval()
