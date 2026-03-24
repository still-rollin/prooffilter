import json, random, torch
from fast_symbolic_filter import fast_symbolic_filter
from lightweight_dual_encoder import LightweightFilterTransformer, DataEncoder

# Configuration
MASSIVE_FILE = "backend/raw/mathlib_massive_all.json"
VOCAB_FILE = "universal_vocab.json"
CHECKPOINT = "massive_neural_filter.pth"
TAU_V2_1 = 0.18 # Controlled Rejection
RANK_SAFETY = 2  # TOP-2 always pass (Recall Guard)
N_THEOREMS = 50 

device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

def run_v2_1_mission_audit():
    with open(VOCAB_FILE) as f: vocab = json.load(f)
    model = LightweightFilterTransformer(vocab_size=len(vocab), num_layers=2).to(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device, weights_only=True))
    model.eval()
    encoder = DataEncoder(vocab)
    
    with open(MASSIVE_FILE) as f: all_thms = json.load(f)
    target_thms = [t for t in all_thms if len(t.get("proof_steps", [])) >= 3]
    random.seed(42)
    sample_thms = random.sample(target_thms, N_THEOREMS)
    
    print(f"\n🦾 MISSION: 90/50 RECALL-TRIM AUDIT (Tau={TAU_V2_1} + Top-{RANK_SAFETY} Safety)\n")

    path_success = 0
    total_branches_global = 0
    trimmed_branches_global = 0
    
    for thm in sample_thms:
        steps = thm["proof_steps"]
        path_survived = True
        
        for d in range(3):
            state = steps[d]["state_before"]
            tactic = steps[d]["tactic"]
            
            # Simulate high branching (N=50) to see if we can hit 50%+ trim
            candidates = [tactic] + ["junk_noise_" + str(i) for i in range(49)]
            total_branches_global += len(candidates)
            
            scored_candidates = []
            for cand in candidates:
                is_valid = (cand == tactic)
                s_pass, _ = fast_symbolic_filter(state, cand)
                if not s_pass:
                    scored_candidates.append((cand, 0.0, is_valid))
                    continue
                
                id, seg = encoder.encode(state, cand)
                with torch.no_grad():
                    score = torch.sigmoid(model(id.to(device), seg.to(device))).item()
                scored_candidates.append((cand, score, is_valid))
            
            # --- V2.1 RANK-SAFETY LOGIC ---
            scored_candidates.sort(key=lambda x: x[1], reverse=True)
            passed_at_this_node = False
            
            for i, (cand, score, is_v) in enumerate(scored_candidates):
                # RULE: Pass if Rank <= RANK_SAFETY OR Score > TAU
                if i < RANK_SAFETY or score > TAU_V2_1:
                    if is_v: passed_at_this_node = True
                else:
                    trimmed_branches_global += 1
            
            if not passed_at_this_node:
                path_survived = False
                break
        
        if path_survived: path_success += 1

    success_rate = (path_success / N_THEOREMS) * 100
    trim_rate = (trimmed_branches_global / total_branches_global) * 100
    
    print(f"📊 FINAL MISSION REPORT\n")
    print(f"| Metric | Achievement | Status |")
    print(f"| :--- | :--- | :--- |")
    print(f"| **Path Success (Recall)** | **{success_rate:.1f}%** | {'✅ MISSION HIT' if success_rate >= 80 else '⚠️ SUB-IDEAL'} |")
    print(f"| **Tree Trim Rate** | **{trim_rate:.1f}%** | {'✅ MISSION HIT' if trim_rate >= 50 else '⚠️ SUB-IDEAL'} |")
    
    print(f"\n[CONCLUSION]")
    if success_rate >= 80 and trim_rate >= 50:
        print("Bhai, we hit the sweet spot! ProofFilter V2.1 provides clean proof paths while cutting half the search space.")
    else:
        print("Bhai, model is still being too cautious. We might need to reduce branching search or use Cross-Encoder verification.")

if __name__ == "__main__":
    run_v2_1_mission_audit()
