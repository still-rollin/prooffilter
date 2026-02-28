import os
import json
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
import time
import numpy as np
from symbolic_filter_poc import symbolic_filter

# --- CONFIG ---
MODEL_PATH = "model_transformer_massive.pth"
VOCAB_PATH = "vocab_transformer_massive.json"
TEST_DATA = "minif2f_formatted.json"
MAX_SEQ_LEN = 512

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

def run_rigor_bench():
    # 1. Setup
    with open(VOCAB_PATH, 'r') as f: vocab = json.load(f)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = FilterTransformer(30000, 256, 8, 4).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    with open(TEST_DATA, 'r') as f: all_thms = json.load(f)
    
    # Prep 200 samples
    samples = []
    for thm in all_thms[:100]:
        state = thm['statement']
        samples.append((state, thm['proof'].split('\n')[0], 1.0))
        bad_tac = "ring" if "ring" not in thm['proof'] else "linarith"
        samples.append((state, bad_tac, 0.0))

    # --- 1. ABLATION STUDY ---
    print("\n--- 1. ABLATION STUDY ---")
    results = {"Symbolic": {"correct": 0}, "Neural": {"correct": 0}, "Hybrid": {"correct": 0}}
    
    for state, tac, label in samples:
        # Symbolic Only (Simple baseline: if it passes symbolic, we guess valid?)
        # Actually, symbolic can only reject. If it doesn't reject, we don't know. 
        # For ablation, let's say Symbolic Only = Reject Hallucinations, else accept.
        keep, _ = symbolic_filter(state, tac)
        sym_pred = 1.0 if keep else 0.0
        if sym_pred == label: results["Symbolic"]["correct"] += 1
        
        # Neural Only
        x = torch.tensor(encode(state, tac, vocab), dtype=torch.long).unsqueeze(0).to(device)
        with torch.no_grad():
            neur_pred = torch.sigmoid(model(x)).item()
        binary_neur = 1.0 if neur_pred > 0.5 else 0.0
        if binary_neur == label: results["Neural"]["correct"] += 1
        
        # Hybrid
        hybrid_pred = binary_neur if keep else 0.0
        if hybrid_pred == label: results["Hybrid"]["correct"] += 1

    print(f"Symbolic Only Acc: {results['Symbolic']['correct']/len(samples)*100:.2f}%")
    print(f"Neural Only Acc:   {results['Neural']['correct']/len(samples)*100:.2f}%")
    print(f"Hybrid Correct Acc: {results['Hybrid']['correct']/len(samples)*100:.2f}%")

    # --- 2. TOP-K RECALL CURVE ---
    print("\n--- 2. TOP-K RECALL CURVE ---")
    k_values = [1, 3, 5, 10, 20]
    recall_at_k = {k: 0 for k in k_values}
    
    # We need a pool of candidates for each theorem
    for thm in all_thms[:50]:
        state = thm['statement']
        golden = thm['proof'].split('\n')[0]
        distractors = ["simp", "rw [h1]", "linarith", "ring", "constructor", "split", "cases h", "apply Eq.refl", "intro", "exact True.intro"]
        pool = [golden] + distractors
        
        # Score each
        scored = []
        for tac in pool:
            keep, _ = symbolic_filter(state, tac)
            if not keep:
                scored.append((tac, -1.0)) # Pruned
            else:
                x = torch.tensor(encode(state, tac, vocab), dtype=torch.long).unsqueeze(0).to(device)
                with torch.no_grad():
                    score = torch.sigmoid(model(x)).item()
                scored.append((tac, score))
        
        # Sort
        ranked = [x[0] for x in sorted(scored, key=lambda x: x[1], reverse=True)]
        
        for k in k_values:
            if golden in ranked[:k]:
                recall_at_k[k] += 1
                
    for k in k_values:
        print(f"Recall @ {k}: {recall_at_k[k]/50*100:.1f}%")

    # --- 3. FILTER SPEED VS LEAN SPEED ---
    print("\n--- 3. LATENCY COMPARISON ---")
    start = time.time()
    for _ in range(100):
        x = torch.tensor(encode(samples[0][0], samples[0][1], vocab), dtype=torch.long).unsqueeze(0).to(device)
        with torch.no_grad():
            _ = model(x)
    neural_time = (time.time() - start) / 100 * 1000
    
    start = time.time()
    for _ in range(100):
        _, _ = symbolic_filter(samples[0][0], samples[0][1])
    sym_time = (time.time() - start) / 100 * 1000
    
    print(f"Neural Inf Time:   {neural_time:.2f} ms")
    print(f"Symbolic Time:     {sym_time:.2f} ms")
    print(f"Total Filter Time: {neural_time + sym_time:.2f} ms")
    print(f"Lean REPL Speed:   100 - 2000 ms (Literature)")

    # --- 4. THRESHOLD SENSITIVITY ---
    print("\n--- 4. THRESHOLD SENSITIVITY ---")
    thresholds = [0.1, 0.3, 0.5, 0.7, 0.9]
    for tau in thresholds:
        tp, fp, tn, fn = 0, 0, 0, 0
        for state, tac, label in samples:
            keep, _ = symbolic_filter(state, tac)
            if not keep:
                pred_binary = 0.0
            else:
                x = torch.tensor(encode(state, tac, vocab), dtype=torch.long).unsqueeze(0).to(device)
                with torch.no_grad():
                    score = torch.sigmoid(model(x)).item()
                pred_binary = 1.0 if score > tau else 0.0
            
            if pred_binary == 1 and label == 1: tp += 1
            if pred_binary == 1 and label == 0: fp += 1
            if pred_binary == 0 and label == 0: tn += 1
            if pred_binary == 0 and label == 1: fn += 1
        
        prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        print(f"Tau {tau:.1f} | Prec: {prec*100:5.1f}% | Rec: {rec*100:5.1f}%")

if __name__ == "__main__":
    run_rigor_bench()
