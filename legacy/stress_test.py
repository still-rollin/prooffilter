import torch, json, random, time, os, re
from typing import List, Tuple, Dict
from fast_symbolic_filter import fast_symbolic_filter
from lightweight_dual_encoder import LightweightFilterTransformer, DataEncoder

# CONFIG
MODEL_V5 = "massive_neural_filter.pth"
VOCAB_FILE = "universal_vocab.json"
MINIF2F_FILE = "backend/processed/minif2f_formatted.json"
device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

class ProofFilterSystem:
    def __init__(self, dual_model_path, vocab):
        self.encoder = DataEncoder(vocab)
        self.dual_model = LightweightFilterTransformer(len(vocab)).to(device)
        self.dual_model.load_state_dict(torch.load(dual_model_path, map_location=device, weights_only=True))
        self.dual_model.eval()

    def filter_and_rank_baseline(self, state, candidates, beam_width=3):
        # Baseline: No filtering, just top-N candidates from generator
        return candidates[:beam_width]

    def filter_and_rank_v5(self, state, candidates, beam_width=3):
        # Full Pipeline Audit
        symbolic_passed = [c for c in candidates if fast_symbolic_filter(state, c)[0]]
        if not symbolic_passed: return []
        
        scores = []
        for cand in symbolic_passed:
            ids, seg = self.encoder.encode(state, cand)
            with torch.no_grad():
                s = torch.sigmoid(self.dual_model(ids.to(device), seg.to(device))).item()
            scores.append((cand, s))
        scores.sort(key=lambda x: x[1], reverse=True)
        return [c for c, s in scores[:beam_width]]

def run_stress_benchmark(n_theorems=50, noise_factor=100):
    with open(VOCAB_FILE) as f: vocab = json.load(f)
    with open(MINIF2F_FILE) as f: minif2f = json.load(f)
    prover = ProofFilterSystem(MODEL_V5, vocab)
    
    samples = random.sample(minif2f, min(n_theorems, len(minif2f)))
    
    print(f"🌋 STRESS TEST: High-Noise Search (Noise={noise_factor})")
    print("-" * 75)
    print(f"{'Method':<15} | {'Path Survival %':<15} | {'Nodes Explored'}")
    print("-" * 75)
    
    results = {}
    for mode in ["Baseline", "ProofFilter"]:
        solved = 0
        nodes = 0
        for thm in samples:
            success, n_count = run_beam_search(thm, prover, mode, noise_factor)
            if success: solved += 1
            nodes += n_count
        results[mode] = {"rate": (solved/n_theorems)*100, "nodes": nodes/n_theorems}
        print(f"{mode:<15} | {results[mode]['rate']:<15.1f}% | {results[mode]['nodes']:.1f}")

def run_beam_search(thm, prover, mode, noise_factor, depth=3):
    proof_steps = [s.strip() for s in thm["proof"].split('\n') if s.strip()]
    state = thm["statement"]
    total_nodes = 0
    
    for d in range(min(depth, len(proof_steps))):
        gt_step = proof_steps[d]
        # Generate massive noise to bury the needle in the haystack
        candidates = [gt_step] + [f"hallucination_{i}" for i in range(noise_factor)]
        random.shuffle(candidates)
        
        if mode == "Baseline":
            # Baseline just takes the first few it sees
            selected = prover.filter_and_rank_baseline(state, candidates, beam_width=3)
        else:
            selected = prover.filter_and_rank_v5(state, candidates, beam_width=3)
            
        total_nodes += len(selected)
        if not any(c == gt_step for c in selected):
            return False, total_nodes
            
    return True, total_nodes

if __name__ == "__main__":
    run_stress_benchmark(60, 100)
