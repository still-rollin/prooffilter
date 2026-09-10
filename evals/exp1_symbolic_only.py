import json, random, torch, time
from prooffilter.fast_symbolic_filter import fast_symbolic_filter

# DATASETS
MINIF2F_FILE = "backend/processed/minif2f_formatted.json"

def ablate_symbolic_filter():
    with open(MINIF2F_FILE) as f: minif2f = json.load(f)
    print("🔬 EXP 1: Symbolic Filter Efficiency & Recall (The 'Gatekeeper' Test)")
    print("-" * 65)
    
    total = 0
    passed_gt = 0
    total_noise_killed = 0
    total_noise = 0
    
    # Scan all (N=337)
    for thm in minif2f:
        # MiniF2F format check (The key was 'statement' vs 'state' and 'proof' vs 'steps')
        state = thm.get("statement", "")
        proof = thm.get("proof", "")
        
        proof_steps = [s.strip() for s in proof.split('\n') if s.strip()]
        if not proof_steps: continue
        gt = proof_steps[0]
        
        # 1. Ground Truth Check
        gt_pass, _ = fast_symbolic_filter(state, gt)
        if gt_pass: passed_gt += 1
        
        # 2. Noise Kill Check (PROPER NOISE GENERATION)
        # Instead of just junk tokens, use broken tactic structures that mimic hallucinations
        noise = [
            f"rw [h_fake_{random.randint(0,100)}]", 
            f"apply h_not_exists", 
            "exact non_existent_variable",
            "left", # Often invalid on equality goals
            "right",
            "intro h1", # Invalid on non-pi goals
            "rw []",
            "apply (",
            "simp at"
        ]
        for n in noise:
            n_pass, reason = fast_symbolic_filter(state, n)
            if not n_pass: 
                total_noise_killed += 1
            total_noise += 1
        
        total += 1
        
    if total == 0: 
        print("❌ No valid proofs found for sampling.")
        return
        
    recall = (passed_gt / total) * 100
    kill_rate = (total_noise_killed / total_noise) * 100
    
    print(f"✅ Total Proofs Sampled: {total}")
    print(f"🛡️ Symbolic Recall (Safe Path Survival): {recall:.1f}%")
    print(f"✂️ Symbolic Noise Kill Rate: {kill_rate:.1f}%")
    print(f"📊 Verdict: Symbolic Filter is a 'Safety-First' Pruner ({recall:.1f}% Recall, {kill_rate:.1f}% Pruning).")

if __name__ == "__main__":
    ablate_symbolic_filter()
