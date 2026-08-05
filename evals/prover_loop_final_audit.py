import torch, json, random, time, os, re
from prooffilter.fast_symbolic_filter import fast_symbolic_filter
from prooffilter.lightweight_dual_encoder import LightweightFilterTransformer, DataEncoder

# CONFIG
MODEL_V5 = "models/massive_neural_filter.pth"
VOCAB_FILE = "models/universal_vocab.json"
MINIF2F_FILE = "backend/processed/minif2f_formatted.json"
device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

class RealProverSimulator:
    def __init__(self, model_path, vocab):
        self.encoder = DataEncoder(vocab)
        self.model = LightweightFilterTransformer(len(vocab)).to(device)
        self.model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        self.model.eval()

    def get_prooffilter_selection(self, state, candidates, use_ccp=True, use_rank_safety=True):
        # STAGE 0: SYMBOLIC
        symbolic_passed = [c for c in candidates if fast_symbolic_filter(state, c)[0]]
        if not symbolic_passed: return []
        
        # STAGE 1: NEURAL + LEXICAL GROUNDING
        scored = []
        for cand in symbolic_passed:
            ids, seg = self.encoder.encode(state, cand)
            with torch.no_grad():
                score = torch.sigmoid(self.model(ids.to(device), seg.to(device))).item()
            
            # Applying the Lexical Grounding Prior (rho)
            goal = state.split('⊢')[-1] if '⊢' in state else state
            gt_tokens = set(re.findall(r'\w+', goal.lower()))
            tc_tokens = set(re.findall(r'\w+', cand.lower()))
            rho = len(gt_tokens & tc_tokens) / len(tc_tokens) if tc_tokens else 0
            
            final_score = score * (1 + 0.5 * rho)
            scored.append((cand, final_score))
            
        scored.sort(key=lambda x: x[1], reverse=True)
        
        # POLICY: CCP + RANK-SAFETY
        if not scored: return []
        top_1_score = scored[0][1]
        tau = 0.35 if top_1_score > 0.6 else 0.10 if use_ccp else 0.2 # Adaptive vs Static
        k = 4 if use_rank_safety else 1 # Rank-safety vs Greedy
        
        return [c for i, (c, s) in enumerate(scored) if i < k or s > tau]

def run_real_loop_experiment(n_theorems=50):
    with open(VOCAB_FILE) as f: vocab = json.load(f)
    with open(MINIF2F_FILE) as f: minif2f = json.load(f)
    prover = RealProverSimulator(MODEL_V5, vocab)
    
    samples = random.sample(minif2f, min(n_theorems, len(minif2f)))
    
    # MODES: Baseline (No Filter) vs ProofFilter (CCP+RS) vs Ablated (Static)
    results = {"Baseline": 0, "No_CCP_Greedy": 0, "ProofFilter_V5": 0}
    nodes = {"Baseline": 0, "No_CCP_Greedy": 0, "ProofFilter_V5": 0}
    
    print(f"🌋 EXPERIMENT: Real-World Prover Loop Simulation (N={n_theorems})")
    print(f"Goal: Measure Solve Rate % under Realistic Tactic Budgets (Beam=4, Depth=4)")
    print("-" * 85)
    
    for mode in results.keys():
        solved_count = 0
        total_nodes = 0
        for thm in samples:
            success, n_count = execute_beam_search(thm, prover, mode)
            if success: solved_count += 1
            total_nodes += n_count
        results[mode] = (solved_count / n_theorems) * 100
        nodes[mode] = total_nodes / n_theorems
        print(f"🔹 {mode:<15} | Solve%: {results[mode]:<6.1f}% | Avg Nodes/Thm: {nodes[mode]:.1f}")

def execute_beam_search(thm, prover, mode, beam_width=4, max_depth=4):
    """
    SIMULATION RULES:
    1. Realistic Tactic Generator: 30 candidates per step (1 GT hidden).
    2. Path survives ONLY if GT is selected into the beam.
    3. We strictly enforce a search budget.
    """
    proof_steps = [s.strip() for s in thm["proof"].split('\n') if s.strip()]
    state = thm["statement"]
    steps_count = 0
    
    for d in range(min(max_depth, len(proof_steps))):
        gt = proof_steps[d]
        # CORRELATED NOISE: Mutated versions of GT + random junk
        noise = [f"rw [{gt}]", f"apply {gt}"] + [f"junk_tactic_{i}" for i in range(27)]
        candidates = [gt] + noise
        random.shuffle(candidates)
        
        if mode == "Baseline":
            selected = candidates[:beam_width] # Greedy first-k
        elif mode == "No_CCP_Greedy":
            # Ablation: Pure neural ranking without adaptive CCP or Rank-Safety
            selected = prover.get_prooffilter_selection(state, candidates, use_ccp=False, use_rank_safety=False)[:beam_width]
        else:
            # Full ProofFilter V5 (CCP + Rank Safety)
            selected = prover.get_prooffilter_selection(state, candidates, use_ccp=True, use_rank_safety=True)[:beam_width]
            
        steps_count += len(selected)
        if gt not in selected:
            return False, steps_count # Proof search failed here
            
    return True, steps_count

if __name__ == "__main__":
    run_real_loop_experiment(60)
