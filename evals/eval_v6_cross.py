import json, random, torch, time, re, os
from prooffilter.fast_symbolic_filter import fast_symbolic_filter
from prooffilter.lightweight_dual_encoder import LightweightFilterTransformer, DataEncoder

# CONFIGURATION
MODEL_V5 = "models/massive_neural_filter.pth"
MODEL_V6 = "models/massive_neural_filter_v6_april.pth"
VOCAB_FILE = "models/universal_vocab.json"
MINIF2F_FILE = "backend/processed/minif2f_formatted.json"
N_SAMPLE = 40
device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

class ProofFilterEvaluator:
    def __init__(self, model_path, vocab):
        self.model = LightweightFilterTransformer(len(vocab)).to(device)
        self.model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        self.model.eval()
        self.encoder = DataEncoder(vocab)
        self.name = os.path.basename(model_path)

    def evaluate_recall(self, state, ground_truth, noise_count=49):
        candidates = [ground_truth] + [f"junk_tactic_{random.randint(0,1000)}" for _ in range(noise_count)]
        random.shuffle(candidates)
        
        passed = []
        scores = []
        for cand in candidates:
            s_pass, _ = fast_symbolic_filter(state, cand)
            if not s_pass: continue
            ids, seg = self.encoder.encode(state, cand)
            with torch.no_grad():
                score = torch.sigmoid(self.model(ids.to(device), seg.to(device))).item()
            scores.append((cand, score))
        
        if not scores: return False, 0
        scores.sort(key=lambda x: x[1], reverse=True)
        # V5 Ranking logic (Top-4 or high tau)
        top_1_score = scores[0][1]
        tau = 0.45 if top_1_score > 0.7 else 0.08
        filtered = [c for i, (c, s) in enumerate(scores) if i < 4 or s > tau]
        return (ground_truth in filtered), len(filtered)

def cross_dataset_eval():
    with open(VOCAB_FILE) as f: vocab = json.load(f)
    with open(MINIF2F_FILE) as f: minif2f = json.load(f)
    
    eval_v5 = ProofFilterEvaluator(MODEL_V5, vocab)
    eval_v6 = ProofFilterEvaluator(MODEL_V6, vocab)
    
    results = {"v5": {"solved": 0, "avg_width": 0}, "v6": {"solved": 0, "avg_width": 0}}
    problems = random.sample(minif2f, min(N_SAMPLE, len(minif2f)))
    
    print(f"📊 CROSS-DATASET EVALUATION: miniF2F (N={len(problems)})")
    print(f"{'Problem':<30} | {'V5 Recall':<10} | {'V6 Recall':<10} | {'Result'}")
    print("-" * 75)
    
    for thm in problems:
        state = thm["statement"]
        proof_steps = [s.strip() for s in thm["proof"].split('\n') if s.strip()]
        if not proof_steps: continue
        gt = proof_steps[0] # Step 1 recall is the best proxy for path survival
        
        v5_ok, v5_w = eval_v5.evaluate_recall(state, gt)
        v6_ok, v6_w = eval_v6.evaluate_recall(state, gt)
        
        if v5_ok: results["v5"]["solved"] += 1
        if v6_ok: results["v6"]["solved"] += 1
        results["v5"]["avg_width"] += v5_w
        results["v6"]["avg_width"] += v6_w
        
        res = "✅ IMPROVED" if (v6_ok and not v5_ok) else ("❌ REGRESSED" if (v5_ok and not v6_ok) else "SAME")
        print(f"{thm['name'][:30]:<30} | {str(v5_ok):<10} | {str(v6_ok):<10} | {res}")

    print("\n🏆 FINAL SCOREBOARD (Recall %)")
    print(f"🔹 V5 (Normal): { (results['v5']['solved']/len(problems))*100:.1f}% Recall | Width: {results['v5']['avg_width']/len(problems):.1f}")
    print(f"🔥 V6 (APRIL):  { (results['v6']['solved']/len(problems))*100:.1f}% Recall | Width: {results['v6']['avg_width']/len(problems):.1f}")
    
if __name__ == "__main__":
    cross_dataset_eval()
