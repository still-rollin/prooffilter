import json, random, torch, time, re, os
from prooffilter.fast_symbolic_filter import fast_symbolic_filter
from prooffilter.lightweight_dual_encoder import LightweightFilterTransformer, DataEncoder

# CONFIGURATION
MODEL_V5 = "models/massive_neural_filter.pth"
MODEL_V9 = "models/massive_neural_filter_v9_elite.pth"
VOCAB_FILE = "models/universal_vocab.json"
MINIF2F_FILE = "backend/processed/minif2f_formatted.json"
N_SAMPLE = 50 
device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

class ProofFilterEvaluatorV9:
    def __init__(self, model_path, vocab):
        self.model = LightweightFilterTransformer(len(vocab)).to(device)
        self.model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        self.model.eval()
        self.encoder = DataEncoder(vocab)

    def evaluate(self, state, ground_truth, noise_count=49):
        # We check both Recall AND Calibration (Score Gap)
        candidates = [ground_truth] + [f"junk_tactic_{random.randint(0,1000)}" for _ in range(noise_count)]
        
        scores = []
        for cand in candidates:
            ids, seg = self.encoder.encode(state, cand)
            with torch.no_grad():
                score = torch.sigmoid(self.model(ids.to(device), seg.to(device))).item()
            scores.append((cand, score))
        
        scores.sort(key=lambda x: x[1], reverse=True)
        # Recall Top-4?
        top_4_candidates = [c for c, s in scores[:4]]
        # Gap?
        gt_score = next(s for c, s in scores if c == ground_truth)
        max_noise = max([s for c, s in scores if c != ground_truth])
        
        return (ground_truth in top_4_candidates), gt_score, max_noise

def elite_v9_audit():
    with open(VOCAB_FILE) as f: vocab = json.load(f)
    with open(MINIF2F_FILE) as f: minif2f = json.load(f)
    
    eval_v5 = ProofFilterEvaluatorV9(MODEL_V5, vocab)
    eval_v9 = ProofFilterEvaluatorV9(MODEL_V9, vocab)
    
    problems = random.sample(minif2f, min(N_SAMPLE, len(minif2f)))
    
    v5_recall_hits = 0
    v9_recall_hits = 0
    v5_total_gap = 0
    v9_total_gap = 0
    
    print(f"🕵️  ELITE AUDIT: V5 vs V9 (MINER EDITION)")
    print(f"{'Problem':<30} | {'V5 Gap':<10} | {'V9 Gap':<10} | {'Status'}")
    print("-" * 75)
    
    for thm in problems:
        state = thm["statement"]
        proof_steps = [s.strip() for s in thm["proof"].split('\n') if s.strip()]
        if not proof_steps: continue
        gt = proof_steps[0]
        
        v5_ok, v5_gt, v5_noise = eval_v5.evaluate(state, gt)
        v9_ok, v9_gt, v9_noise = eval_v9.evaluate(state, gt)
        
        if v5_ok: v5_recall_hits += 1
        if v9_ok: v9_recall_hits += 1
        
        v5_gap = v5_gt - v5_noise
        v9_gap = v9_gt - v9_noise
        v5_total_gap += v5_gap
        v9_total_gap += v9_gap
        
        status = "✅ SHARPENED" if (v9_gap > v5_gap + 0.1) else ("❌ DULLED" if (v9_gap < v5_gap - 0.1) else "STABLE")
        print(f"{thm['name'][:30]:<30} | {v5_gap:.4f}   | {v9_gap:.4f}   | {status}")

    print("\n🏆 RESULTS SUMMARY (N=50)")
    print(f"🔹 V5 Recall: {v5_recall_hits*2}% | Avg Gap: {v5_total_gap/50:.4f}")
    print(f"🔥 V9 Recall: {v9_recall_hits*2}% | Avg Gap: {v9_total_gap/50:.4f}")

if __name__ == "__main__":
    elite_v9_audit()
