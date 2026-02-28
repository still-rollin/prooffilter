import json
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
import time
import os
import random
from symbolic_filter_poc import symbolic_filter

# --- CONFIG ---
DATA_FILE = "mathlib_massive_all.json"
VOCAB_FILE = "vocab_transformer_massive.json"
MODEL_FILE = "model_transformer_massive.pth"
MAX_SEQ_LEN = 512
NUM_TEST_THEOREMS = 50

# --- MODEL (Same as training) ---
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

def simulate_search_efficiency():
    print("Loading ProofFilter Components...")
    with open(VOCAB_FILE, 'r') as f:
        vocab = json.load(f)
    
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = FilterTransformer(len(vocab), 256, 8, 4).to(device)
    model.load_state_dict(torch.load(MODEL_FILE, map_location=device))
    model.eval()

    print("Loading Test Theorems...")
    with open(DATA_FILE, 'r') as f:
        all_data = json.load(f)
    random.shuffle(all_data)
    test_set = all_data[:NUM_TEST_THEOREMS]

    results = {
        "total_steps": 0,
        "unfiltered_calls": 0,
        "filtered_calls": 0,
        "safety_hits": 0, # Was the correct tactic in our Top K?
        "total_time_saved": 0
    }

    print("\n" + "="*50)
    print(" END-TO-END SEARCH EFFICIENCY (Simulation)")
    print("="*50)

    # Simulated Lean Latency (ms)
    LEAN_LATENCY = 300 # 300ms per tactic execution

    common_tactics = ["simp", "rw", "apply", "exact", "intro", "cases", "induction", "linarith", "ring"]

    for thm in test_set:
        for step in thm['proof_steps']:
            state = step['state_before']
            correct_tac = step['tactic']
            results["total_steps"] += 1

            # 1. Simulate Generator (LLM) producing 50 tactics
            # (1 correct + 24 decoys + 25 hallucinations)
            candidates = [correct_tac]
            hallucinations = [f"rw [h_fake_{i}]" for i in range(25)]
            decoys = [f"{random.choice(common_tactics)} {random.choice(['h1', 'h2', 'h3', ''])}" for i in range(24)]
            candidates += hallucinations + decoys
            random.shuffle(candidates)

            # WITHOUT FILTER
            # All 50 would go to Lean
            results["unfiltered_calls"] += len(candidates)

            # WITH FILTER
            start_filter = time.time()
            
            # Phase A: Symbolic
            passed_symbolic = []
            for c in candidates:
                keep, _ = symbolic_filter(state, c)
                if keep: passed_symbolic.append(c)
            
            # Phase B: Neural Ranking
            final_top_k = []
            if passed_symbolic:
                X_list = [torch.tensor(encode(state, c, vocab), dtype=torch.long) for c in passed_symbolic]
                X = pad_sequence(X_list, batch_first=True, padding_value=0).to(device)
                
                with torch.no_grad():
                    logits = model(X).squeeze()
                    if logits.dim() == 0: logits = logits.unsqueeze(0)
                    scores = torch.sigmoid(logits).cpu().numpy()
                
                # Take Top 5
                ranked = sorted(zip(passed_symbolic, scores), key=lambda x: x[1], reverse=True)
                final_top_k = [x[0] for x in ranked[:5]]
            
            results["filtered_calls"] += len(final_top_k)
            if correct_tac in final_top_k:
                results["safety_hits"] += 1
            
    # Metrics
    reduction = results["unfiltered_calls"] / results["filtered_calls"] if results["filtered_calls"] > 0 else 0
    accuracy = results["safety_hits"] / results["total_steps"]
    time_unfiltered = results["unfiltered_calls"] * LEAN_LATENCY / 1000
    time_filtered = results["filtered_calls"] * LEAN_LATENCY / 1000
    
    print(f"Total Proof Steps Tested: {results['total_steps']}")
    print("-" * 30)
    print(f"Generator Candidates  : {results['unfiltered_calls']}")
    print(f"Filtered Lean Calls    : {results['filtered_calls']}")
    print(f"Compute Reduction   : {reduction:.1f}x \u26a1")
    print(f"Safety/Accuracy (Top-5): {accuracy*100:.1f}% \u2705")
    print("-" * 30)
    print(f"Est. Latency (Baseline): {time_unfiltered:.1f}s")
    print(f"Est. Latency (Filtered): {time_filtered:.1f}s")
    print(f"Wall-Clock Speedup     : {time_unfiltered/time_filtered:.1f}x \ud83c\udfc3")

if __name__ == "__main__":
    simulate_search_efficiency()
