import json, random, torch
from fast_symbolic_filter import fast_symbolic_filter
from lightweight_dual_encoder import LightweightFilterTransformer, DataEncoder

# Configuration
MASSIVE_FILE = "backend/raw/mathlib_massive_all.json"
VOCAB_FILE = "universal_vocab.json"
CHECKPOINT = "massive_neural_filter.pth"
TRIAL_TAUS = [0.05, 0.08, 0.10, 0.15, 0.21]
N_THEOREMS = 50 

device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

def run_recovery_audit():
    with open(VOCAB_FILE) as f: vocab = json.load(f)
    model = LightweightFilterTransformer(vocab_size=len(vocab), num_layers=2).to(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device, weights_only=True))
    model.eval()
    encoder = DataEncoder(vocab)
    
    with open(MASSIVE_FILE) as f: all_thms = json.load(f)
    target_thms = [t for t in all_thms if len(t.get("proof_steps", [])) >= 3]
    random.seed(42)
    sample_thms = random.sample(target_thms, N_THEOREMS)
    
    print(f"\n🛠️ REDESIGNING FILTER BALANCE (Auditing across {len(TRIAL_TAUS)} Thresholds)\n")
    print(f"| Tau (Threshold) | Path Success (Depth 3) | Branch Trim Rate | Status |")
    print(f"| :--- | :--- | :--- | :--- |")

    for tau in TRIAL_TAUS:
        path_success = 0
        total_branches = 0
        trimmed_branches = 0
        
        for thm in sample_thms:
            steps = thm["proof_steps"]
            path_survived = True
            
            for d in range(3):
                state = steps[d]["state_before"]
                tactic = steps[d]["tactic"]
                
                # Mock a small local search area (1 valid + 7 bad)
                candidates = [tactic] + ["junk"]*7
                total_branches += len(candidates)
                
                # Check Ground Truth Survival
                s_pass, _ = fast_symbolic_filter(state, tactic)
                if not s_pass:
                    path_survived = False
                else:
                    id, seg = encoder.encode(state, tactic)
                    with torch.no_grad():
                        score = torch.sigmoid(model(id.to(device), seg.to(device))).item()
                    if score <= tau: path_survived = False
                
                # Check Trim Rate for this node
                for cand in candidates:
                    cs_pass, _ = fast_symbolic_filter(state, cand)
                    if not cs_pass:
                        trimmed_branches += 1
                        continue
                    cid, cseg = encoder.encode(state, cand)
                    with torch.no_grad():
                        cscore = torch.sigmoid(model(cid.to(device), cseg.to(device))).item()
                    if cscore <= tau: trimmed_branches += 1
                
                if not path_survived: break
            
            if path_survived: path_success += 1
            
        success_rate = (path_success / N_THEOREMS) * 100
        trim_rate = (trimmed_branches / total_branches) * 100
        
        status = "❌ Too Risky" if success_rate < 80 else ("✅ OPTIMAL" if success_rate >= 85 and trim_rate > 20 else "⚠️ Too Loose")
        print(f"| {tau:.2f} | {success_rate:.1f}% | {trim_rate:.1f}% | {status} |")

if __name__ == "__main__":
    run_recovery_audit()
