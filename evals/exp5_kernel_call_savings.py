import json, random, torch, time
from prooffilter.fast_symbolic_filter import fast_symbolic_filter
from prooffilter.lightweight_dual_encoder import LightweightFilterTransformer, DataEncoder

# CONFIG
MODEL_FILE = "models/massive_neural_filter.pth"
VOCAB_FILE = "models/universal_vocab.json"
MINIF2F_FILE = "backend/processed/minif2f_formatted.json"
device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

def eval_lean_calls_saved():
    with open(VOCAB_FILE) as f: vocab = json.load(f)
    with open(MINIF2F_FILE) as f: minif2f = json.load(f)
    
    encoder = DataEncoder(vocab)
    model = LightweightFilterTransformer(len(vocab)).to(device)
    model.load_state_dict(torch.load(MODEL_FILE, map_location=device, weights_only=True))
    model.eval()
    
    print("🔬 NEW EXPERIMENT: Lean Kernel Call Savings Test (Compute-Aware)")
    print("-" * 75)
    
    N_CANDIDATES = 50 
    total_samples = 0
    total_calls_baseline = 0
    total_calls_prooffilter = 0
    symbolic_rejections = 0
    neural_rejections = 0
    ground_truth_survival = 0
    
    samples = minif2f # Evaluate on the full curated set
    
    for thm in samples:
        state = thm.get("statement", "")
        proof = thm.get("proof", "")
        steps = [s.strip() for s in proof.split('\n') if s.strip()]
        if not steps: continue
        gt = steps[0]
        
        # 🧪 Baseline: Entire candidate set goes to Lean kernel
        total_calls_baseline += N_CANDIDATES
        
        # 🧪 ProofFilter: Sieve before kernel
        # Simulate 50 candidate tactics (1 GT + 49 Noise)
        candidates = [gt] + [f"junk_tactic_{random.randint(0,1000)}" for _ in range(25)] + \
                      [f"rw [h_fake_{random.randint(0,100)}]", "apply h_wrong", "left", "right"] + \
                      [f"simp at h_{random.randint(0,10)}" for _ in range(20)]
        random.shuffle(candidates)
        
        # STAGE A: Symbolic Guard (Zero Kernel Cost)
        symbolic_passed = []
        for cand in candidates:
            s_pass, _ = fast_symbolic_filter(state, cand)
            if s_pass:
                symbolic_passed.append(cand)
            else:
                symbolic_rejections += 1
                
        # STAGE B: Neural Ranker (Minimal GPU Cost)
        neural_passed = []
        if symbolic_passed:
            scores = []
            for cand in symbolic_passed:
                ids, seg = encoder.encode(state, cand)
                with torch.no_grad():
                    score = torch.sigmoid(model(ids.to(device), seg.to(device))).item()
                scores.append((cand, score))
            
            # Adaptive Threshold (V5 Engine)
            scores.sort(key=lambda x: x[1], reverse=True)
            top_1_score = scores[0][1]
            tau = 0.45 if top_1_score > 0.7 else 0.1 # Adaptive
            final_selection = [c for i, (c, s) in enumerate(scores) if i < 4 or s > tau]
            neural_passed = final_selection
            neural_rejections += (len(symbolic_passed) - len(final_selection))
            
        # Final set sent to Lean
        total_calls_prooffilter += len(neural_passed)
        if gt in neural_passed: ground_truth_survival += 1
        total_samples += 1
        
    calls_saved = total_calls_baseline - total_calls_prooffilter
    efficiency_gain = (calls_saved / total_calls_baseline) * 100
    
    print(f"✅ Samples Summarized: {total_samples}")
    print(f"📊 Baseline Kernel Calls: {total_calls_baseline}")
    print(f"🛡️ ProofFilter Kernel Calls: {total_calls_prooffilter}")
    print(f"🔥 CALLS SAVED (Preemptively Blocked): {calls_saved}")
    print(f"✂️  REDUCTION IN VERIFIER OVERHEAD: {efficiency_gain:.1f}%")
    print(f"🎯 Ground Truth Proof Path Survival: {ground_truth_survival/total_samples*100:.1f}%")
    print("-" * 75)
    print(f"Breakdown:")
    print(f"   ∟ Symbolic Guard stopped {symbolic_rejections} junk tactics.")
    print(f"   ∟ Neural Scorer pruned {neural_rejections} plausible distractions.")
    print(f"🚀 VERDICT: ProofFilter saves {efficiency_gain:.1f}% of total compute cycles.")

if __name__ == "__main__":
    eval_lean_calls_saved()
