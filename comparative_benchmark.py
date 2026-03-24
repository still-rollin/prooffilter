import torch, json, random, time, os, re
from typing import List, Tuple, Dict
from fast_symbolic_filter import fast_symbolic_filter
from lightweight_dual_encoder import LightweightFilterTransformer, DataEncoder

# CONFIG
MODEL_V5 = "massive_neural_filter.pth"
MODEL_V6 = "massive_neural_filter_v6_april.pth"
VOCAB_FILE = "universal_vocab.json"
MINIF2F_FILE = "backend/processed/minif2f_formatted.json"
device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

class ProofFilterSystem:
    def __init__(self, dual_model_path, rerank_model_path, vocab):
        self.encoder = DataEncoder(vocab)
        self.dual_model = LightweightFilterTransformer(len(vocab)).to(device)
        self.dual_model.load_state_dict(torch.load(dual_model_path, map_location=device, weights_only=True))
        self.dual_model.eval()
        self.rerank_model = LightweightFilterTransformer(len(vocab)).to(device)
        self.rerank_model.load_state_dict(torch.load(rerank_model_path, map_location=device, weights_only=True))
        self.rerank_model.eval()

    def filter_and_rank_baseline(self, state, candidates, top_k=5):
        """Vanilla Baseline (Just random/first-k)"""
        return [(c, 1.0) for c in candidates[:top_k]]

    def filter_and_rank_v5(self, state, candidates, top_k=5):
        """Dual-Encoder Only (Old V5)"""
        scores = []
        for cand in candidates:
            passed, _ = fast_symbolic_filter(state, cand)
            if not passed: continue
            ids, seg = self.encoder.encode(state, cand)
            with torch.no_grad():
                s = torch.sigmoid(self.dual_model(ids.to(device), seg.to(device))).item()
            scores.append((cand, s))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def filter_and_rank_v10(self, state, candidates, top_k=5):
        """The New Elite V10 (2-Stage + Lexical Grounding)"""
        # STAGE 0: SYMBOLIC
        symbolic_passed = [c for c in candidates if fast_symbolic_filter(state, c)[0]]
        if not symbolic_passed: return []
        
        # STAGE 1: DUAL-ENCODER + GROUNDING PRIOR
        dual_scores = []
        for cand in symbolic_passed:
            ids, seg = self.encoder.encode(state, cand)
            with torch.no_grad():
                base_s = torch.sigmoid(self.dual_model(ids.to(device), seg.to(device))).item()
            grounding = self._calculate_lexical_grounding(state, cand)
            dual_scores.append((cand, base_s * (1 + 0.5 * grounding)))
        
        dual_scores.sort(key=lambda x: x[1], reverse=True)
        stage2_top = [c for c, s in dual_scores[:10]]
        
        # STAGE 2: CROSS-ENCODER RERANK (V6 Auditor)
        final_scores = []
        for cand in stage2_top:
            ids, seg = self.encoder.encode(state, cand)
            with torch.no_grad():
                v_score = torch.sigmoid(self.rerank_model(ids.to(device), seg.to(device))).item()
            final_scores.append((cand, v_score))
            
        final_scores.sort(key=lambda x: x[1], reverse=True)
        return final_scores[:top_k]

    def _calculate_lexical_grounding(self, state: str, tactic: str) -> float:
        goal = state.split('⊢')[-1] if '⊢' in state else state
        goal_tokens = set(re.findall(r'\w+', goal.lower()))
        tac_tokens = set(re.findall(r'\w+', tactic.lower()))
        if not tac_tokens: return 0.0
        return len(goal_tokens & tac_tokens) / len(tac_tokens)

def run_comparative_benchmark(n_theorems=50):
    with open(VOCAB_FILE) as f: vocab = json.load(f)
    with open(MINIF2F_FILE) as f: minif2f = json.load(f)
    prover = ProofFilterSystem(MODEL_V5, MODEL_V6, vocab)
    
    samples = random.sample(minif2f, min(n_theorems, len(minif2f)))
    results = {"Baseline": 0, "V5": 0, "Elite_V10": 0}
    widths = {"Baseline": 0, "V5": 0, "Elite_V10": 0}
    
    print(f"📊 {n_theorems} THEOREMS: COMPARATIVE BEAM SEARCH BENCHMARK")
    print("-" * 75)
    print(f"{'Method':<15} | {'Solve %':<10} | {'Avg Nodes'}")
    print("-" * 75)
    
    for mode in ["Baseline", "V5", "Elite_V10"]:
        solved = 0
        total_nodes = 0
        for thm in samples:
            success, nodes = run_beam_search_logic(thm, prover, mode)
            if success: solved += 1
            total_nodes += nodes
        results[mode] = (solved / n_theorems) * 100
        widths[mode] = total_nodes / n_theorems
        print(f"{mode:<15} | {results[mode]:<10.1f}% | {widths[mode]:.1f}")

def run_beam_search_logic(thm, prover, mode, depth=3, beam_width=3):
    proof_steps = [s.strip() for s in thm["proof"].split('\n') if s.strip()]
    state = thm["statement"]
    nodes = 0
    
    for d in range(min(depth, len(proof_steps))):
        gt_step = proof_steps[d]
        candidates = [gt_step] + [f"junk_tactic_{random.randint(0,1000)}" for _ in range(30)] # 31 candidates
        
        if mode == "Baseline": selected = prover.filter_and_rank_baseline(state, candidates, beam_width)
        elif mode == "V5": selected = prover.filter_and_rank_v5(state, candidates, beam_width)
        else: selected = prover.filter_and_rank_v10(state, candidates, beam_width)
        
        nodes += len(selected)
        if not any(c == gt_step for c, s in selected): return False, nodes
        
    return True, nodes

if __name__ == "__main__":
    run_comparative_benchmark(60)
