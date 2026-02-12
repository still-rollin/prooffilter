import json
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils.rnn import pad_sequence
from collections import Counter
from sklearn.metrics import accuracy_score
import numpy as np
import time
import math

# --- CONFIGURATION ---
DATA_FILE = "mathlib_massive_all.json"
NUM_SAMPLES = 20000 
BATCH_SIZE = 64
EPOCHS = 5
EMBED_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 2
MAX_SEQ_LEN = 256
VOCAB_SIZE_LIMIT = 10000 
LR = 0.0005

# --- LOGGING UTILS ---
def log_metric(name, value):
    print(f"[METRIC] {name}: {value}")

def print_hist(name, values):
    try:
        hist, _ = np.histogram(values, bins=10, range=(0,1))
        # Visual bars
        mx = max(hist) if len(hist)>0 and max(hist)>0 else 1
        print(f"\n{name} Histogram:")
        for i, count in enumerate(hist):
            bar = "#" * int(count/mx * 20)
            print(f"  {i/10:.1f}-{ (i+1)/10:.1f}: {bar} ({count})")
    except: pass

# --- DATA LOADING & CORRUPTION ---
def corrupt_tactic(tactic, vocab_keys):
    # Deterministic-ish corruption
    # Swap tactic keyword with another valid tactic
    tokens = tactic.split()
    if not tokens: return tactic
    
    # Simple strategy: If it starts with a keyword, replace it
    keywords = ["simp", "rw", "apply", "exact", "intro", "cases", "have", "let", "refine"]
    if tokens[0] in keywords:
        candidates = [k for k in keywords if k != tokens[0]]
        tokens[0] = random.choice(candidates)
        return " ".join(tokens)
        
    # Else shuffle
    if len(tokens) > 2:
        random.shuffle(tokens)
        return " ".join(tokens)
        
    return tactic

def load_data_20k():
    print(f"Loading {NUM_SAMPLES} samples from {DATA_FILE}...")
    try:
        with open(DATA_FILE, 'r', encoding='utf-8') as f:
            raw = json.load(f)
            random.shuffle(raw)
    except Exception as e:
        print(f"Error: {e}")
        return [], []

    data = []
    # Collect valid samples
    count = 0
    for thm in raw:
        for step in thm['proof_steps']:
            if len(step['tactic']) < 2: continue
            data.append({"state": step['state_before'], "tactic": step['tactic'], "label": 1})
            count += 1
            if count >= NUM_SAMPLES: break
        if count >= NUM_SAMPLES: break
        
    # Generate Vocab from VALID data first
    vocab = build_vocab(data)
    vocab_keys = list(vocab.keys())
    
    # Generate Invalid Samples
    print("Generating Corruptions...")
    processed_data = []
    for item in data:
         # Valid
         processed_data.append(item)
         # Invalid
         bad = corrupt_tactic(item["tactic"], vocab_keys)
         if bad != item["tactic"]:
             processed_data.append({"state": item["state"], "tactic": bad, "label": 0})
             
    random.shuffle(processed_data)
    split = int(0.8 * len(processed_data))
    return processed_data[:split], processed_data[split:], vocab

def build_vocab(data):
    print("Building Vocab...")
    counts = Counter()
    for item in data:
        counts.update(item["state"].replace('\n', ' ').split())
        counts.update(item["tactic"].replace(';', ' ').replace('[', ' ').replace(']', ' ').split())
        
    vocab = {"<PAD>": 0, "<UNK>": 1, "<SEP>": 2, "<CLS>": 3}
    for token, _ in counts.most_common(VOCAB_SIZE_LIMIT - 4):
        vocab[token] = len(vocab)
        
    print(f"Vocab Size: {len(vocab)}")
    return vocab

# --- TOKENIZER ---
class Tokenizer:
    def __init__(self, vocab):
        self.vocab = vocab
        self.unk_metrics = {"total": 0, "unk": 0}
        self.trunc_metrics = {"total": 0, "truncated": 0}
        
    def encode(self, state, tactic):
        s_raw = state.replace('\n', ' ').split()
        t_raw = tactic.replace(';', ' ').replace('[', ' ').split()
        
        # Vocab Check
        s_toks = []
        for t in s_raw:
            idx = self.vocab.get(t, 1)
            s_toks.append(idx)
            self.unk_metrics["total"] += 1
            if idx == 1: self.unk_metrics["unk"] += 1
            
        t_toks = []
        for t in t_raw:
            idx = self.vocab.get(t, 1)
            t_toks.append(idx)
            self.unk_metrics["total"] += 1
            if idx == 1: self.unk_metrics["unk"] += 1
            
        # Truncate
        self.trunc_metrics["total"] += 1
        if len(s_toks) > 128: self.trunc_metrics["truncated"] += 1
        s_toks = s_toks[:128]
        t_toks = t_toks[:64]
        
        return ([3] + s_toks + [2] + t_toks + [2])[:MAX_SEQ_LEN]

# --- MODEL ---
class TransformerModel(nn.Module):
    def __init__(self, vocab_size, embed, heads, layers):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed, padding_idx=0)
        self.pos = nn.Embedding(MAX_SEQ_LEN, embed)
        enc = nn.TransformerEncoderLayer(embed, heads, embed*4, batch_first=True)
        self.tf = nn.TransformerEncoder(enc, layers)
        self.fc = nn.Linear(embed, 1)
    
    def forward(self, x):
        b, l = x.shape
        p = torch.arange(l, device=x.device).expand(b, l)
        e = self.emb(x) + self.pos(p)
        return self.fc(self.tf(e, src_key_padding_mask=(x==0))[:, 0, :])

# --- EXPERIMENTS ---
def run_sanity_check(train_data, vocab):
    print("\n🧪 4. OVERFIT SANITY TEST (200 Samples)")
    small_data = train_data[:200]
    tok = Tokenizer(vocab)
    model = TransformerModel(len(vocab), EMBED_DIM, NUM_HEADS, NUM_LAYERS)
    opt = optim.Adam(model.parameters(), lr=0.001)
    crit = nn.BCEWithLogitsLoss()
    
    for e in range(10): # Quick 10 epochs
        model.train()
        loss_val = 0
        for i in range(0, len(small_data), 32):
            batch = small_data[i:i+32]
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
            loss_val += loss.item()
            
    print(f"Sanity Final Loss: {loss_val / (200//32+1):.4f}")
    if (loss_val / (200//32+1)) > 0.4:
        print("🚨 SANITY CHECK FAILED! Model not trying to overfit.")
        return False
    print("✅ Sanity Check Passed.")
    return True

def run_full_training():
    print("="*50)
    print("PRE-FLIGHT CHECK 20k")
    print("="*50)
    
    # 1. Load Data
    train, test, vocab = load_data_20k()
    if not train: return
    
    tok = Tokenizer(vocab)
    
    # 2. Diagnostics
    print("\n📊 3. DATASET DIAGNOSTICS")
    # Encode a batch to populate metrics
    _ = [tok.encode(d['state'], d['tactic']) for d in train[:1000]]
    
    unk_rate = tok.unk_metrics['unk'] / tok.unk_metrics['total'] * 100
    trunc_rate = tok.trunc_metrics['truncated'] / tok.trunc_metrics['total'] * 100
    
    log_metric("Vocab Size", len(vocab))
    log_metric("UNK Rate", f"{unk_rate:.2f}%")
    log_metric("Truncation Rate", f"{trunc_rate:.2f}%")
    
    if unk_rate > 20: print("⚠️ WARNING: UNK Rate High (>20%)")
    
    # 3. Sanity Check
    if not run_sanity_check(train, vocab): return
    
    # 4. Full Training
    print("\n🧠 1. CORE TRAINING METRICS")
    model = TransformerModel(len(vocab), EMBED_DIM, NUM_HEADS, NUM_LAYERS)
    opt = optim.Adam(model.parameters(), lr=LR)
    crit = nn.BCEWithLogitsLoss()
    
    best_acc = 0.0
    
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        steps = 0
        start_t = time.time()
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
            total_loss += loss.item()
            steps += 1
            
        train_loss = total_loss / steps
        print(f"Epoch {epoch+1}: Loss {train_loss:.4f} | Time {time.time()-start_t:.1f}s")
        
        # Validation
        model.eval()
        probs, truths = [], []
        with torch.no_grad():
            for i in range(0, len(test), BATCH_SIZE):
                batch = test[i:i+BATCH_SIZE]
                seqs = [torch.tensor(tok.encode(d['state'], d['tactic'])) for d in batch]
                pad = pad_sequence(seqs, batch_first=True, padding_value=0)
                y = torch.tensor([d['label'] for d in batch], dtype=torch.float32)
                out = torch.sigmoid(model(pad).squeeze())
                if out.ndim==0: out=out.unsqueeze(0)
                if out.shape != y.shape: out = out.view_as(y)
                probs.extend(out.tolist())
                truths.extend(y.tolist())
                
        preds = [1 if p > 0.5 else 0 for p in probs]
        acc = accuracy_score(truths, preds)
        log_metric(f"Val Accuracy (Epoch {epoch+1})", f"{acc:.4f}")
        
    # 5. Advanced Metrics
    print("\n🎯 2. REAL OBJECTIVE METRICS (Precision/Recall Curve)")
    
    # Probability Hists
    valid_probs = [p for p, t in zip(probs, truths) if t == 1]
    invalid_probs = [p for p, t in zip(probs, truths) if t == 0]
    print_hist("Valid Scores", valid_probs)
    print_hist("Invalid Scores", invalid_probs)
    
    # Threshold Tuning
    print("\nThreshold Analysis:")
    for thresh in [0.5, 0.7, 0.9, 0.95, 0.99]:
        y_p = [1 if p >= thresh else 0 for p in probs]
        # Calculate Recall(Valid) and Rejection(Invalid)
        valid_kept = sum(1 for p, t in zip(y_p, truths) if p==1 and t==1)
        valid_total = sum(1 for t in truths if t==1)
        
        invalid_killed = sum(1 for p, t in zip(y_p, truths) if p==0 and t==0)
        invalid_total = sum(1 for t in truths if t==0)
        
        recall = valid_kept / valid_total if valid_total else 0
        rejection = invalid_killed / invalid_total if invalid_total else 0
        
        print(f"Thresh {thresh:.2f}: Valid Recall={recall:.4f} | Invalid Rejection={rejection:.4f}")

if __name__ == "__main__":
    run_full_training()
