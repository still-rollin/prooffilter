import json
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from collections import Counter
from sklearn.metrics import classification_report, accuracy_score, precision_recall_fscore_support
import numpy as np
import time

# --- CONFIGURATION ---
DATASET_SIZES = [2000, 5000, 10000]
BATCH_SIZE = 32
EPOCHS = 5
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
    tokens = tactic.split()
    if not tokens: return tactic
    tokens[0] = random.choice(["simp", "rw", "apply", "exact", "intro", "cases"])
    return " ".join(tokens)

def load_data(limit):
    print(f"Loading {limit} samples...")
    data = []
    try:
        with open("mathlib_massive_all.json", "r", encoding='utf-8') as f:
            raw = json.load(f)
            random.shuffle(raw)
    except: return []

    count = 0
    for thm in raw:
        for step in thm['proof_steps']:
            if len(step['tactic']) < 2: continue
            
            # Valid
            data.append({"state": step['state_before'], "tactic": step['tactic'], "label": 1})
            
            # Invalid
            bad = corrupt_tactic(step['tactic'])
            if bad != step['tactic']:
                data.append({"state": step['state_before'], "tactic": bad, "label": 0})
            
            count += 2
            if count >= limit: break
        if count >= limit: break
        
    random.shuffle(data)
    split = int(0.8 * len(data))
    return data[:split], data[split:]

class UnifiedTokenizer:
    def __init__(self):
        self.token2idx = {"<PAD>": 0, "<UNK>": 1, "<SEP>": 2, "<CLS>": 3}
        for t in VOCAB_TACTICS: self.token2idx[t] = len(self.token2idx)
    
    def fit(self, samples):
        counts = Counter()
        for s in samples: imports = s["state"].replace('\n', ' ').split(); counts.update(imports)
        for t, _ in counts.most_common(5000):
            if t not in self.token2idx: self.token2idx[t] = len(self.token2idx)
            
    def encode(self, state, tactic):
        s_tokens = [self.token2idx.get(t, 1) for t in state.replace('\n', ' ').split()][:MAX_LEN]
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

def analyze_model(model, test_data, tok):
    model.eval()
    probs, truths = [], []
    sig = nn.Sigmoid()
    
    with torch.no_grad():
        for i in range(0, len(test_data), 32):
            batch = test_data[i:i+32]
            seqs = [torch.tensor(tok.encode(d["state"], d["tactic"])) for d in batch]
            pad = pad_sequence(seqs, batch_first=True, padding_value=0)
            y = torch.tensor([d["label"] for d in batch], dtype=torch.float32)
            
            out = sig(model(pad).squeeze())
            if out.ndim==0: out=out.unsqueeze(0)
            probs.extend(out.tolist())
            truths.extend(y.tolist())
            
    # 1. Histograms
    valid_probs = [p for p, t in zip(probs, truths) if t == 1]
    invalid_probs = [p for p, t in zip(probs, truths) if t == 0]
    
    print("\n[Analysis 1] Probability Histograms")
    def print_hist(name, values):
        hist, _ = np.histogram(values, bins=10, range=(0,1))
        print(f"{name}: {hist}")
        # visual
        mx = max(hist) if len(hist)>0 else 1
        bars = ["#" * int(h/mx * 20) for h in hist]
        for i, b in enumerate(bars):
            print(f"  {i/10:.1f}-{ (i+1)/10:.1f}: {b} ({hist[i]})")
            
    print_hist("Valid Predictions", valid_probs)
    print_hist("Invalid Predictions", invalid_probs)
    
    # 2. Threshold Tuning
    print("\n[Analysis 2] Threshold Tuning")
    # Sort pairs by prob descending
    pairs = sorted(zip(probs, truths), key=lambda x: x[0], reverse=True)
    
    best_thresh = 0.5
    best_rej = 0.0
    
    # Check thresholds
    for thresh in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
        y_pred = [1 if p >= thresh else 0 for p in probs]
        tp = sum(1 for p, t in zip(y_pred, truths) if p==1 and t==1)
        fn = sum(1 for p, t in zip(y_pred, truths) if p==0 and t==1)
        tn = sum(1 for p, t in zip(y_pred, truths) if p==0 and t==0)
        fp = sum(1 for p, t in zip(y_pred, truths) if p==1 and t==0)
        
        recall_valid = tp / (tp + fn) if (tp+fn) > 0 else 0
        rejection_rate = tn / (tn + fp) if (tn+fp) > 0 else 0
        
        print(f"Thresh {thresh:.2f}: Valid Recall={recall_valid:.4f} | Invalid Rejection={rejection_rate:.4f}")
        
        if recall_valid >= 0.99:
            best_thresh = thresh
            best_rej = rejection_rate
            
    print(f"\n>> At 99% Valid Recall, we reject {best_rej*100:.1f}% of garbage.")

def run_scaling():
    results = {}
    
    for size in DATASET_SIZES:
        print(f"\n{'='*40}")
        print(f"Running Experiment: Size {size}")
        print(f"{'='*40}")
        
        train, test = load_data(size)
        if not train: continue
        
        tok = UnifiedTokenizer()
        tok.fit(train)
        print(f"Vocab: {len(tok.token2idx)}")
        
        model = TinyTransformer(len(tok.token2idx), EMBED_DIM, NUM_HEADS, NUM_LAYERS)
        opt = optim.Adam(model.parameters(), lr=LR)
        crit = nn.BCEWithLogitsLoss()
        
        # Train
        for e in range(EPOCHS):
            model.train()
            loss_sum = 0
            random.shuffle(train)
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
            print(f"  Epoch {e+1}: Loss {loss_sum / (len(train)//BATCH_SIZE+1):.4f}")
            
        # Eval
        model.eval()
        preds, truths = [], []
        sig = nn.Sigmoid()
        with torch.no_grad():
             for i in range(0, len(test), BATCH_SIZE):
                batch = test[i:i+BATCH_SIZE]
                seqs = [torch.tensor(tok.encode(d['state'], d['tactic'])) for d in batch]
                pad = pad_sequence(seqs, batch_first=True, padding_value=0)
                y = torch.tensor([d['label'] for d in batch], dtype=torch.float32)
                out = sig(model(pad).squeeze())
                if out.ndim==0: out=out.unsqueeze(0)
                preds.extend((out > 0.5).float().tolist())
                truths.extend(y.tolist())
        
        acc = accuracy_score(truths, preds)
        print(f"  Accuracy: {acc:.4f}")
        results[size] = acc
        
        # If largest model, analyze deep
        if size == max(DATASET_SIZES):
            analyze_model(model, test, tok)
            
    print("\n[Analysis 3] Scaling Curve")
    for sz, acc in results.items():
        print(f"Size {sz}: {acc:.4f}")

if __name__ == "__main__":
    run_scaling()
