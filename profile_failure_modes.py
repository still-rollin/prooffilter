import json
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
import os
import random
from collections import defaultdict, Counter

# --- CONFIG ---
DATA_FILE = "mathlib_massive_all.json"
VOCAB_FILE = "vocab_transformer_massive.json"
# Use the latest checkpoint
MODEL_FILE = "model_transformer_massive.pth"
MAX_SEQ_LEN = 512
SAMPLE_SIZE = 5000 

# --- MODEL DEFINITION (Must match training script) ---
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

def profile_failures():
    print("Loading Vocab...")
    with open(VOCAB_FILE, 'r') as f:
        vocab = json.load(f)
    
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using Device: {device}")
    
    model = FilterTransformer(len(vocab), 256, 8, 4).to(device)
    try:
        model.load_state_dict(torch.load(MODEL_FILE, map_location=device))
        print("Model Loaded Successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    model.eval()
    crit = nn.BCEWithLogitsLoss(reduction='none')

    print(f"Loading {SAMPLE_SIZE} samples for profiling...")
    with open(DATA_FILE, 'r') as f:
        full_data = json.load(f)
    
    # Flatten and subset
    flattened = []
    for thm in full_data:
        for step in thm['proof_steps']:
            flattened.append({
                'state': step['state_before'],
                'tactic': step['tactic'],
                'label': 1.0 # Only profiling valid samples to see where it rejects truth
            })
    
    random.shuffle(flattened)
    samples = flattened[:SAMPLE_SIZE]
    
    category_losses = defaultdict(list)
    
    print("Inferencing...")
    with torch.no_grad():
        for i in range(0, len(samples), 32): # Batch size 32 for speed
            batch_samples = samples[i:i+32]
            
            # Encode
            X_list = [torch.tensor(encode(s['state'], s['tactic'], vocab), dtype=torch.long) for s in batch_samples]
            X = pad_sequence(X_list, batch_first=True, padding_value=0).to(device)
            y = torch.ones(len(batch_samples), device=device)
            
            logits = model(X).squeeze()
            if logits.dim() == 0: logits = logits.unsqueeze(0)
            
            losses = crit(logits, y).cpu().numpy()
            
            for s, l in zip(batch_samples, losses):
                # Tactic Category (First Token)
                tac_head = s['tactic'].split()[0] if s['tactic'] else "EMPTY"
                category_losses[tac_head].append(l)

    # --- RESULTS ---
    print("\n" + "="*40)
    print(" FAILURE MODE DIAGNOSTICS (Valid Path Rejection)")
    print("="*40)
    print(f"{'Tactic Family':<15} | {'N':<6} | {'Mean Loss':<10} | {'Failure Rate'}")
    print("-" * 55)
    
    summary = []
    for tac, losses in category_losses.items():
        if len(losses) < 20: continue # Skip rare ones
        mean_loss = sum(losses) / len(losses)
        # Failure rate = count of samples with loss > 0.69 (worse than random)
        fail_count = sum(1 for l in losses if l > 0.69)
        fail_rate = fail_count / len(losses)
        summary.append((tac, len(losses), mean_loss, fail_rate))
    
    # Sort by Mean Loss Descending
    summary.sort(key=lambda x: x[2], reverse=True)
    
    for tac, n, ml, fr in summary:
        print(f"{tac:<15} | {n:<6} | {ml:.4f}     | {fr*100:.1f}%")

    print("\n>> ANALYSIS:")
    hardest = summary[0][0]
    easiest = summary[-1][0]
    print(f"- Hardest Category: {hardest} (Higher complexity, likely requires more context)")
    print(f"- Easiest Category: {easiest} (Structural/Deterministic)")

if __name__ == "__main__":
    profile_failures()
