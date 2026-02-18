import json
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils.rnn import pad_sequence
from collections import Counter
import numpy as np

# --- CONFIGURATION ---
NUM_SAMPLES = 5000 
BATCH_SIZE = 32
EPOCHS = 5
EMBED_DIM = 64
NUM_HEADS = 4
NUM_LAYERS = 2
LR = 0.001

VOCAB_SIZES = [2000, 10000, 30000]

def corrupt_tactic(tactic):
    tokens = tactic.split()
    if not tokens: return tactic
    tokens[0] = random.choice(["simp", "rw", "apply", "exact", "intro", "cases"])
    return " ".join(tokens)

def load_data():
    print(f"Loading {NUM_SAMPLES} samples...")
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
                if len(tactic) < 3: continue
                # Valid
                data.append({"state": state, "tactic": tactic, "label": 1})
                # Invalid
                bad = corrupt_tactic(tactic)
                if bad != tactic:
                    data.append({"state": state, "tactic": bad, "label": 0})
                
                count += 2
                if count >= NUM_SAMPLES: break
            if count >= NUM_SAMPLES: break
            
    except: return []
    random.shuffle(data)
    split = int(0.8 * len(data))
    return data[:split], data[split:]

class UnifiedTokenizer:
    def __init__(self, vocab_size):
        self.vocab_size = vocab_size
        self.token2idx = {"<PAD>": 0, "<UNK>": 1, "<SEP>": 2, "<CLS>": 3}
        
    def fit(self, samples):
        # Build Large Count
        counts = Counter()
        for s in samples:
            counts.update(s["state"].replace('\n', ' ').split())
            counts.update(s["tactic"].replace(';', ' ').replace('[', ' ').split())
            
        for token, _ in counts.most_common(self.vocab_size - 4):
            if token not in self.token2idx:
                self.token2idx[token] = len(self.token2idx)
                
    def encode(self, state, tactic):
        s_tokens = [self.token2idx.get(t, 1) for t in state.replace('\n', ' ').split()][:128]
        t_tokens = [self.token2idx.get(t, 1) for t in tactic.replace(';', ' ').split()][:64]
        return ([3] + s_tokens + [2] + t_tokens + [2])[:512]

class TinyTransformer(nn.Module):
    def __init__(self, vocab, embed, heads, layers):
        super().__init__()
        self.emb = nn.Embedding(vocab, embed, padding_idx=0)
        self.pos = nn.Embedding(512, embed)
        self.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(embed, heads, embed*4, batch_first=True), layers)
        self.fc = nn.Linear(embed, 1)
        
    def forward(self, x):
        b, l = x.shape
        p = torch.arange(l, device=x.device).expand(b, l)
        e = self.emb(x) + self.pos(p)
        return self.fc(self.tf(e, src_key_padding_mask=(x==0))[:, 0, :])

def run_vocab_scaling():
    train, test = load_data()
    print(f"Train: {len(train)} | Test: {len(test)}")
    
    results = {}
    
    for vsize in VOCAB_SIZES:
        print(f"\nEvaluating Vocab Size: {vsize}")
        
        tok = UnifiedTokenizer(vsize)
        tok.fit(train)
        print(f"Actual Vocab Size: {len(tok.token2idx)}")
        
        model = TinyTransformer(len(tok.token2idx), EMBED_DIM, NUM_HEADS, NUM_LAYERS)
        opt = optim.Adam(model.parameters(), lr=LR)
        crit = nn.BCEWithLogitsLoss()
        
        # Train
        for e in range(EPOCHS):
            model.train()
            random.shuffle(train)
            loss_sum = 0
            for i in range(0, len(train), BATCH_SIZE):
                batch = train[i:i+BATCH_SIZE]
                seqs = [torch.tensor(tok.encode(d['state'], d['tactic'])) for d in batch]
                pad = pad_sequence(seqs, batch_first=True, padding_value=0)
                y = torch.tensor([d['label'] for d in batch], dtype=torch.float32)
                
                opt.zero_grad()
                out = model(pad).squeeze()
                if out.ndim==0: out=out.unsqueeze(0)
                if out.shape != y.shape: out = out.view_as(y)
                loss = crit(out, y)
                loss.backward()
                opt.step()
                loss_sum += loss.item()
            # print(f"  Epoch {e+1}: Loss {loss_sum/(len(train)//BATCH_SIZE+1):.4f}")
            
        # Eval
        model.eval()
        correct = 0
        with torch.no_grad():
             for i in range(0, len(test), BATCH_SIZE):
                batch = test[i:i+BATCH_SIZE]
                seqs = [torch.tensor(tok.encode(d['state'], d['tactic'])) for d in batch]
                pad = pad_sequence(seqs, batch_first=True, padding_value=0)
                y = torch.tensor([d['label'] for d in batch], dtype=torch.float32)
                out = torch.sigmoid(model(pad).squeeze())
                if out.ndim==0: out=out.unsqueeze(0)
                preds = (out > 0.5).float()
                correct += (preds == y).sum().item()
        
        acc = correct / len(test)
        print(f"  Accuracy: {acc:.4f}")
        results[vsize] = acc
        
    print("\n[Scaling Results]")
    for v, acc in results.items():
        print(f"Vocab {v}: {acc:.4f}")

if __name__ == "__main__":
    run_vocab_scaling()
