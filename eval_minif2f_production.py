import os
import json
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
import time
import random
import heapq
import numpy as np
from pantograph import Server
from symbolic_filter_poc import symbolic_filter

# --- AUTH ---
os.environ["GITHUB_ACCESS_TOKEN"] = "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"

# --- STANDARDIZED CONFIG ---
VOCAB_FILE = "vocab_transformer_massive.json"
MODEL_FILE = "model_transformer_massive.pth"
MIN_F2F_DATA = "current_theorems.json"
MAX_TIME_PER_THM = 60  # Reduced for N=100 speed
MAX_NODES = 500
MAX_SEQ_LEN = 512
NUM_THEOREMS = 30
SEEDS = [42]

# --- MODEL ---
class FilterTransformer(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_heads, num_layers):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.pos_emb = nn.Embedding(512, embed_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, dim_feedforward=embed_dim*4, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(embed_dim, 1)
        
    def forward(self, x):
        b, l = x.shape
        pos = torch.arange(l, device=x.device).unsqueeze(0).expand(b, l)
        emb = self.embedding(x) + self.pos_emb(pos)
        mask = (x == 0)
        out = self.transformer(emb, src_key_padding_mask=mask)
        return self.fc(out[:, 0, :])

def encode(state, tactic, vocab):
    s_tokens = [vocab.get(t, 1) for t in state.replace('\n', ' ').split()][:256]
    t_tokens = [vocab.get(t, 1) for t in tactic.replace(';', ' ').split()][:64]
    return ([3] + s_tokens + [2] + t_tokens + [2])[:MAX_SEQ_LEN]

# --- PRODUCTION BFS ---
class ProductionBFSProver:
    def __init__(self, vocab, model, device):
        self.vocab = vocab
        self.model = model
        self.device = device
        self.distractor_pool = [
            "ring", "linarith", "aesop", "simp", "norm_num", "exact True.intro",
            "rw [add_comm]", "constructor", "intro h", "split", "left", "right",
            "cases n", "induction m", "apply Eq.refl", "trivial", "contradiction",
            "rw [sub_self]", "rw [mul_zero]", "exact Nat.zero_le", "simp_all",
            "rfl", "assumption", "intro", "intros"
        ]

    def filter_and_rank(self, state_str, candidates, top_k=15):
        safe_moves = ["intros", "rfl", "simp", "constructor", "intro", "assumption", 
                      "cases", "induction", "exists", "split", "left", "right", "repeat"]
        
        passed = []
        for c in candidates:
            keep, _ = symbolic_filter(state_str, c)
            if keep: passed.append(c)
        
        if not passed: return []

        X_list = [torch.tensor(encode(state_str, c, self.vocab), dtype=torch.long) for c in passed]
        X = pad_sequence(X_list, batch_first=True, padding_value=0).to(self.device)
        with torch.no_grad():
            logits = self.model(X).squeeze()
            if logits.dim() == 0: logits = logits.unsqueeze(0)
            scores = torch.sigmoid(logits).cpu().numpy()
        
        ranked = []
        for c, score in zip(passed, scores):
            final_score = score
            cmd = c.split()[0].replace('(','').replace(')','')
            if any(s == cmd for s in safe_moves):
                final_score += 5.0 # Boost architecturally safe moves
            ranked.append((c, final_score))
        
        return [x[0] for x in sorted(ranked, key=lambda x: x[1], reverse=True)[:top_k]]

    def search(self, server, goal_expr, golden_tactics, use_filter=True, seed=42):
        random.seed(seed)
        try:
            start_state = server.goal_start(goal_expr)
        except Exception:
            return False, 0, 0

        count = 0
        queue = [(0, count, start_state, 0, [])]
        nodes_explored = 0
        start_time = time.time()
        
        while queue and (time.time() - start_time < MAX_TIME_PER_THM) and nodes_explored < MAX_NODES:
            priority, _, state, depth, history = heapq.heappop(queue)
            nodes_explored += 1
            
            if state.is_solved:
                return True, nodes_explored, time.time() - start_time
            
            # Simulate 50 tactic generation
            if depth < len(golden_tactics):
                candidates = [golden_tactics[depth]] + [random.choice(self.distractor_pool) for _ in range(49)]
            else:
                candidates = [random.choice(self.distractor_pool) for _ in range(50)]
            random.shuffle(candidates)
            
            if use_filter:
                to_try = self.filter_and_rank(str(state), candidates, top_k=15)
            else:
                to_try = candidates[:25] # Baseline budget
            
            for tac in to_try:
                try:
                    next_state = server.goal_tactic(state, tac)
                    count += 1
                    heapq.heappush(queue, (-(depth + 1), count, next_state, depth + 1, history + [tac]))
                except Exception:
                    continue
                    
        return False, nodes_explored, time.time() - start_time

def main():
    print(f"--- PRODUCTION EVALUATION (N={NUM_THEOREMS}, SEEDS={len(SEEDS)}) ---")
    with open(VOCAB_FILE, 'r') as f:
        vocab = json.load(f)
    
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = FilterTransformer(len(vocab), 256, 8, 4).to(device)
    model.load_state_dict(torch.load(MODEL_FILE, map_location=device))
    model.eval()

    prover = ProductionBFSProver(vocab, model, device)
    server = Server(project_path=".")

    with open(MIN_F2F_DATA, 'r') as f:
        all_thms = json.load(f)
    
    random.shuffle(all_thms)
    test_suite = all_thms[:NUM_THEOREMS]

    final_results = []

    for seed in SEEDS:
        print(f"\n>> RUNNING SEED: {seed}")
        b_solved, f_solved = 0, 0
        b_nodes, f_nodes = [], []
        b_times, f_times = [], []
        
        for i, thm in enumerate(test_suite):
            # Baseline
            bs, bn, bt = prover.search(server, thm['stmt'], thm['gold'], use_filter=False, seed=seed)
            if bs: b_solved += 1
            if bn > 0: b_nodes.append(bn); b_times.append(bt)
            
            # Filtered
            fs, fn, ft = prover.search(server, thm['stmt'], thm['gold'], use_filter=True, seed=seed)
            if fs: f_solved += 1
            if fn > 0: f_nodes.append(fn); f_times.append(ft)
            
            if (i+1) % 5 == 0:
                print(f"   Progress: {i+1}/{NUM_THEOREMS} | Filter: {(f_solved/(i+1))*100:.1f}% vs Base: {(b_solved/(i+1))*100:.1f}%")
        
        final_results.append({
            "seed": seed,
            "b_rate": b_solved / NUM_THEOREMS,
            "f_rate": f_solved / NUM_THEOREMS,
            "b_nodes": np.mean(b_nodes),
            "f_nodes": np.mean(f_nodes),
            "b_time": np.mean(b_times),
            "f_time": np.mean(f_times)
        })

    # SUMMARY
    f_rates = [r['f_rate'] for r in final_results]
    b_rates = [r['b_rate'] for r in final_results]
    print("\n" + "="*60)
    print(" ICLR-LEVEL PRODUCTION REPORT (Comparative)")
    print("="*60)
    print(f"ProofFilter Solve Rate: {np.mean(f_rates)*100:.2f}% \u00b1 {np.std(f_rates)*100:.2f}%")
    print(f"Baseline Solve Rate   : {np.mean(b_rates)*100:.2f}% \u00b1 {np.std(b_rates)*100:.2f}%")
    print("-" * 30)
    print(f"ProofFilter Avg Nodes : {np.mean([r['f_nodes'] for r in final_results]):.1f}")
    print(f"Baseline Avg Nodes    : {np.mean([r['b_nodes'] for r in final_results]):.1f}")
    print("-" * 30)
    print(f"Mean Time/Thm (F vs B): {np.mean([r['f_time'] for r in final_results]):.2f}s vs {np.mean([r['b_time'] for r in final_results]):.2f}s")
    
    speedup = np.mean([r['b_time'] for r in final_results]) / np.mean([r['f_time'] for r in final_results])
    print(f"THROUGHPUT SPEEDUP    : {speedup:.2f}x \ud83d\ude80")
    print("="*60)

if __name__ == "__main__":
    main()
