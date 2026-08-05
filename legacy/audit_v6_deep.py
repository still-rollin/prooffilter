import json, random, torch, time, re, os
from fast_symbolic_filter import fast_symbolic_filter
from lightweight_dual_encoder import LightweightFilterTransformer, DataEncoder

# CONFIGURATION
MODEL_V5 = "massive_neural_filter.pth"
MODEL_V6 = "massive_neural_filter_v6_april.pth"
VOCAB_FILE = "universal_vocab.json"
MINIF2F_FILE = "backend/processed/minif2f_formatted.json"
N_SAMPLE = 50 # More samples
device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

class ProofFilterEvaluatorV2:
    def __init__(self, model_path, vocab):
        self.model = LightweightFilterTransformer(len(vocab)).to(device)
        self.model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        self.model.eval()
        self.encoder = DataEncoder(vocab)
        self.name = os.path.basename(model_path)

    def get_scores(self, state, ground_truth, noise_count=49):
        # We manually check the score of ground truth AND noise
        candidates = [ground_truth] + [f"junk_tactic_{random.randint(0,1000)}" for _ in range(noise_count)]
        
        results = []
        for cand in candidates:
            # s_pass, _ = fast_symbolic_filter(state, cand) # Disable symbolic to check neural-only raw signal
            ids, seg = self.encoder.encode(state, cand)
            with torch.no_grad():
                score = torch.sigmoid(self.model(ids.to(device), seg.to(device))).item()
            results.append((cand, score))
        return results

def deep_audit_v6():
    with open(VOCAB_FILE) as f: vocab = json.load(f)
    with open(MINIF2F_FILE) as f: minif2f = json.load(f)
    
    eval_v5 = ProofFilterEvaluatorV2(MODEL_V5, vocab)
    eval_v6 = ProofFilterEvaluatorV2(MODEL_V6, vocab)
    
    problems = random.sample(minif2f, min(N_SAMPLE, len(minif2f)))
    
    print(f"🕵️  DEEP AUDIT: V5 vs V6 Neural Calibration")
    print(f"{'Problem':<30} | {'GT Score V5':<12} | {'GT Score V6':<12} | {'Avg Noise V6'}")
    print("-" * 85)
    
    for thm in problems:
        state = thm["statement"]
        proof_steps = [s.strip() for s in thm["proof"].split('\n') if s.strip()]
        if not proof_steps: continue
        gt = proof_steps[0]
        
        v5_all = eval_v5.get_scores(state, gt)
        v6_all = eval_v6.get_scores(state, gt)
        
        gt_score_v5 = next(s for c, s in v5_all if c == gt)
        gt_score_v6 = next(s for c, s in v6_all if c == gt)
        noise_v6 = [s for c, s in v6_all if c != gt]
        avg_noise_v6 = sum(noise_v6) / len(noise_v6)
        
        print(f"{thm['name'][:30]:<30} | {gt_score_v5:.4f}       | {gt_score_v6:.4f}       | {avg_noise_v6:.4f}")

if __name__ == "__main__":
    deep_audit_v6()
