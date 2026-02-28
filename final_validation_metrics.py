import os
import json
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
import time
from symbolic_filter_poc import symbolic_filter

# --- CONFIG ---
MODEL_PATH = "model_transformer_massive.pth" # This is our symlinked HPC master
VOCAB_PATH = "vocab_transformer_massive.json"
TEST_DATA = "minif2f_formatted.json" # UNSEEN DATA
BATCH_SIZE = 32
MAX_SEQ_LEN = 512

# --- MODEL ---
class FilterTransformer(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_heads, num_layers):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.pos_emb = nn.Embedding(512, embed_dim) # Match training architecture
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

def run_metrics():
    # 1. Setup
    with open(VOCAB_PATH, 'r') as f: vocab = json.load(f)
    print(f"Vocab Loaded: {len(vocab)} tokens.")
    
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = FilterTransformer(30000, 256, 8, 4).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    print(f"HPC Master Model Loaded.")

    # 2. Data Preparation
    with open(TEST_DATA, 'r') as f: all_thms = json.load(f)
    
    # Generate balanced test set: 100 Positives, 100 Negatives
    samples = []
    for thm in all_thms[:100]:
        state = thm['statement']
        # Positive
        samples.append((state, thm['proof'].split('\n')[0], 1.0))
        # Negative (Random tactic common in Lean)
        bad_tac = "ring" if "ring" not in thm['proof'] else "linarith"
        samples.append((state, bad_tac, 0.0))

    # 3. Execution
    correct = 0
    tp, fp, tn, fn = 0, 0, 0, 0
    symbolic_rejections = 0
    
    print("\nEvaluating on Zero-Shot MiniF2F...")
    
    for state, tac, label in samples:
        # Step A: Symbolic Guard
        keep, reason = symbolic_filter(state, tac)
        if not keep:
            symbolic_rejections += 1
            pred = 0.0
        else:
            # Step B: Neural Sieve
            x = torch.tensor(encode(state, tac, vocab), dtype=torch.long).unsqueeze(0).to(device)
            with torch.no_grad():
                logits = model(x)
                pred = torch.sigmoid(logits).item()
        
        # Classification (Threshold 0.5)
        binary_pred = 1.0 if pred > 0.5 else 0.0
        
        if binary_pred == label: correct += 1
        
        if binary_pred == 1 and label == 1: tp += 1
        if binary_pred == 1 and label == 0: fp += 1
        if binary_pred == 0 and label == 0: tn += 1
        if binary_pred == 0 and label == 1: fn += 1

    # 4. Final Reporting
    acc = correct / len(samples)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0
    
    print("\n" + "="*40)
    print("      FINAL VALIDATION REPORT      ")
    print("="*40)
    print(f"Zero-Shot Accuracy : {acc*100:.2f}%")
    print(f"Precision          : {prec*100:.2f}%")
    print(f"Recall (Safety)    : {rec*100:.2f}%")
    print(f"Symbolic Rejections: {symbolic_rejections}")
    print("-" * 20)
    print(f"False Positives    : {fp} (Noise passed)")
    print(f"False Negatives    : {fn} (Valid paths pruned)")
    print("="*40)

if __name__ == "__main__":
    run_metrics()
