import json
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from collections import Counter
from sklearn.metrics import classification_report, accuracy_score
import time

# --- CONFIGURATION ---
NUM_SAMPLES = 2000 # Increased for better signal
BATCH_SIZE = 32
EPOCHS = 10 
EMBED_DIM = 64
NUM_HEADS = 4
NUM_LAYERS = 2
MAX_LEN = 128
LR = 0.001

VOCAB_TACTICS = {
    "intro", "intros", "exact", "apply", "have", "let", "assumption", "trivial", "exfalso", "contradiction", 
    "simp", "simp_all", "dsimp", "rw", "rewrite", "rfl", "refl", "ring", "ring_nf", "field_simp", "norm_num", "norm_cast",
    "cases", "rcases", "induction", "constructor", "split", "left", "right", "exists", "use", "refine",
    "linarith", "nlinarith", "polyrith", "linear_combination", "gcongr", "positivity", "decide",
    "specialize", "clear", "subst", "rename_i", "repeat", "all_goals", "by", "calc", "calc", "sorry",
    "->", "<-", ":=", "\u2200", "\u2203", "\u2194", "\u2227", "\u2228", "\u00ac", "\u2264", "\u2265",
    "+", "-", "*", "^", "=", "<", ">", ",", ":", "|"
}

def corrupt_tactic(tactic):
    # Swap tactic to a completely different VALID tactic word 
    # to force semantic check, not syntax check.
    # e.g. "simp" -> "ring"
    tokens = tactic.split()
    if not tokens: return tactic
    
    # Simple corruption: Replace the main tactic with another valid one
    # This simulates "Wrong Tactic for Goal"
    tokens[0] = random.choice(["simp", "rw", "apply", "exact", "intro", "cases"])
    return " ".join(tokens)

def load_data():
    print(f"Loading {NUM_SAMPLES} samples from massive dataset...")
    data = []
    try:
        with open("mathlib_massive_all.json", "r", encoding='utf-8') as f:
            raw = json.load(f)
            random.shuffle(raw)
            
        count = 0
        for thm in raw:
            for step in thm['proof_steps']:
                state = step['state_before']
                tactic = step['tactic']
                
                # Filter out trivial steps
                if len(tactic) < 3: continue
                
                # 1. Valid Evaluation
                data.append({"state": state, "tactic": tactic, "label": 1})
                
                # 2. Invalid Evaluation (Wrong Tactic Logic)
                bad_tac = corrupt_tactic(tactic)
                if bad_tac != tactic:
                    data.append({"state": state, "tactic": bad_tac, "label": 0})
                
                count += 2
                if count >= NUM_SAMPLES: break
            if count >= NUM_SAMPLES: break
            
    except Exception as e: return []
        
    random.shuffle(data)
    split = int(0.8 * len(data))
    return data[:split], data[split:]

class UnifiedTokenizer:
    def __init__(self):
        self.token2idx = {"<PAD>": 0, "<UNK>": 1, "<SEP>": 2, "<CLS>": 3}
        for t in VOCAB_TACTICS:
            if t not in self.token2idx: self.token2idx[t] = len(self.token2idx)
            
    def fit(self, samples):
        # Add top 2000 common words from states
        counts = Counter()
        for s in samples:
            counts.update(s["state"].replace('\n', ' ').split())
        for token, _ in counts.most_common(5000):
            if token not in self.token2idx:
                self.token2idx[token] = len(self.token2idx)
                
    def encode(self, state, tactic):
        # Format: [CLS] State [SEP] Tactic
        s_tokens = [self.token2idx.get(t, 1) for t in state.replace('\n', ' ').split()]
        t_tokens = [self.token2idx.get(t, 1) for t in tactic.replace(';', ' ').split()]
        
        # Max len constraint
        s_tokens = s_tokens[:MAX_LEN]
        t_tokens = t_tokens[:64] # Truncate tactic too
        seq = [3] + s_tokens + [2] + t_tokens + [2]
        return seq[:512] # Hard cap

class TinyTransformer(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_heads, num_layers):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        # Learnable Positional Encodings (Simple)
        self.pos_emb = nn.Embedding(512, embed_dim) # Increased to 512 safely
        
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, dim_feedforward=embed_dim*4, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(embed_dim, 1)
        
    def forward(self, x):
        batch, seq_len = x.shape
        pos = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(batch, seq_len)
        emb = self.embedding(x) + self.pos_emb(pos)
        mask = (x == 0)
        out = self.transformer(emb, src_key_padding_mask=mask)
        return self.fc(out[:, 0, :])

def run_state_experiment_debug():
    train_data, test_data = load_data()
    print(f"Train: {len(train_data)} | Test: {len(test_data)}")
    
    tok = UnifiedTokenizer()
    tok.fit(train_data)
    print(f"Vocab Size: {len(tok.token2idx)}")
    
    # DEBUG: Show encoding
    print("\n--- Encoding Sample ---")
    s = train_data[0]
    enc = tok.encode(s['state'], s['tactic'])
    print(f"State: {s['state'][:30]}...")
    print(f"Tactic: {s['tactic']}")
    print(f"Encoded: {enc[:10]}...")
    
    def get_batches(data, batch_size):
        for i in range(0, len(data), batch_size):
            batch = data[i:i+batch_size]
            seqs = [torch.tensor(tok.encode(d["state"], d["tactic"]), dtype=torch.long) for d in batch]
            padded = pad_sequence(seqs, batch_first=True, padding_value=0)
            labels = torch.tensor([d["label"] for d in batch], dtype=torch.float32)
            yield padded, labels
            
    model = TinyTransformer(len(tok.token2idx), EMBED_DIM, NUM_HEADS, NUM_LAYERS)
    opt = optim.Adam(model.parameters(), lr=LR)
    crit = nn.BCEWithLogitsLoss()
    
    print("\nTraining Transformer...")
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        steps = 0
        for X, y in get_batches(train_data, BATCH_SIZE):
            opt.zero_grad()
            out = model(X).squeeze()
            if out.ndim==0: out = out.unsqueeze(0)
            if out.shape != y.shape: out = out.view_as(y)
            loss = crit(out, y)
            loss.backward()
            opt.step()
            total_loss += loss.item()
            steps += 1
        print(f"Epoch {epoch+1}: Loss {total_loss/steps:.4f}")
        
    print("\nEvaluating...")
    model.eval()
    preds, truths = [], []
    sig = nn.Sigmoid()
    
    with torch.no_grad():
        for X, y in get_batches(test_data, BATCH_SIZE):
            out = sig(model(X).squeeze())
            if out.ndim==0: out = out.unsqueeze(0)
            if out.shape != y.shape: out = out.view_as(y)
            p = (out > 0.5).float().tolist()
            if isinstance(p, float): p = [p]
            preds.extend(p)
            truths.extend(y.tolist())
            
    print(classification_report(truths, preds, target_names=["Invalid", "Valid"]))

if __name__ == "__main__":
    run_state_experiment_debug()
