import json, random, torch, time
from prooffilter.fast_symbolic_filter import fast_symbolic_filter
from prooffilter.lightweight_dual_encoder import LightweightFilterTransformer, DataEncoder

# CONFIG
MODEL_FILE = "models/massive_neural_filter.pth"
VOCAB_FILE = "models/universal_vocab.json"
MINIF2F_FILE = "backend/processed/minif2f_formatted.json"
device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

def eval_tau_sensitivity():
    with open(VOCAB_FILE) as f: vocab = json.load(f)
    with open(MINIF2F_FILE) as f: minif2f = json.load(f)
    
    encoder = DataEncoder(vocab)
    model = LightweightFilterTransformer(len(vocab)).to(device)
    model.load_state_dict(torch.load(MODEL_FILE, map_location=device, weights_only=True))
    model.eval()
    
    print("🔬 EXP 4: Tau Sensitivity Analysis (The 'Recall-Trim' Tradeoff Curve)")
    print("-" * 75)
    print(f"{'Tau':<8} | {'Recall':<10} | {'Trim Rate':<10} | {'Avg Width'}")
    print("-" * 75)
    
    taus = [0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8]
    
    samples = random.sample(minif2f, min(100, len(minif2f)))
    
    for tau in taus:
        lives_saved = 0
        total_widths = 0
        total = 0
        
        for thm in samples:
            state = thm.get("statement", "")
            proof = thm.get("proof", "")
            steps = [s.strip() for s in proof.split('\n') if s.strip()]
            if not steps: continue
            gt = steps[0]
            
            # Simulate 50 candidate tactics
            candidates = [gt] + [f"tactic_{random.randint(0,1000)}" for _ in range(49)]
            
            selected = []
            for cand in candidates:
                # Symbolic Guard
                s_pass, _ = fast_symbolic_filter(state, cand)
                if not s_pass: continue
                
                # Neural Filter
                ids, seg = encoder.encode(state, cand)
                with torch.no_grad():
                    score = torch.sigmoid(model(ids.to(device), seg.to(device))).item()
                
                if score > tau:
                    selected.append(cand)
            
            if gt in selected: lives_saved += 1
            total_widths += len(selected)
            total += 1
            
        recall = (lives_saved / total) * 100
        trim = (1 - ( (total_widths/total) / 50)) * 100
        avg_w = total_widths/total
        
        print(f"{tau:<8.2f} | {recall:<10.1f}% | {trim:<10.1f}% | {avg_w:.1f}")

if __name__ == "__main__":
    eval_tau_sensitivity()
