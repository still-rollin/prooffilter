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
NUM_SAMPLES = 2000 
BATCH_SIZE = 32
EPOCHS = 10 
EMBED_DIM = 64
HIDDEN_DIM = 128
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

def load_data():
    print(f"Loading {NUM_SAMPLES} samples (Massive Mathlib)...")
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
                
                # 1. Valid (Syntax Only: We ignore State)
                data.append({"tactic": tactic, "label": 1})
                
                # 2. Invalid (Corrupted Tactic)
                bad_tac = corrupt_tactic(tactic)
                if bad_tac != tactic:
                    data.append({"tactic": bad_tac, "label": 0})
                
                count += 2
                if count >= NUM_SAMPLES: break
            if count >= NUM_SAMPLES: break
    except: return []
    random.shuffle(data)
    split = int(0.8 * len(data))
    return data[:split], data[split:]

class UnifiedTokenizer:
    def __init__(self):
        self.token2idx = {"<PAD>": 0, "<UNK>": 1, "<ID>": 2}
        for t in VOCAB_TACTICS:
            if t not in self.token2idx: self.token2idx[t] = len(self.token2idx)
            
    def fit(self, samples):
        # Scan TACTICS to build large vocab
        counts = Counter()
        for s in samples:
            counts.update(s["tactic"].replace(';', ' ').replace('[', ' ').replace(']', ' ').split())
        
        # Add top 2000 tactic tokens (lemmas!)
        for token, _ in counts.most_common(2000):
            if token not in self.token2idx:
                self.token2idx[token] = len(self.token2idx)
                
    def encode(self, tactic):
        tokens = [self.token2idx.get(t, 2) for t in tactic.replace(';', ' ').replace('[', ' ').replace(']', ' ').split()]
        return tokens

class ProofLSTM(nn.Module):
    def __init__(self, vocab, embed, hidden):
        super().__init__()
        self.emb = nn.Embedding(vocab, embed, padding_idx=0)
        self.lstm = nn.LSTM(embed, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, 1)
        
    def forward(self, x):
        _, (h, _) = self.lstm(self.emb(x))
        return self.fc(h[-1])

def run_experiment_lstm_large_vocab():
    train_data, test_data = load_data()
    print(f"Train: {len(train_data)} | Test: {len(test_data)}")
    
    tok = UnifiedTokenizer()
    tok.fit(train_data)
    print(f"Vocab Size: {len(tok.token2idx)}")
    
    # DEBUG encoding
    print(f"Encoded Sample: {tok.encode(train_data[0]['tactic'])}")
    
    def get_batches(data, batch_size):
        for i in range(0, len(data), batch_size):
            batch = data[i:i+batch_size]
            seqs = [torch.tensor(tok.encode(d["tactic"]), dtype=torch.long) for d in batch]
            seqs = [s if len(s)>0 else torch.tensor([0], dtype=torch.long) for s in seqs]
            padded = pad_sequence(seqs, batch_first=True, padding_value=0)
            labels = torch.tensor([d["label"] for d in batch], dtype=torch.float32)
            yield padded, labels
            
    model = ProofLSTM(len(tok.token2idx), EMBED_DIM, HIDDEN_DIM)
    opt = optim.Adam(model.parameters(), lr=LR)
    crit = nn.BCEWithLogitsLoss()
    
    print("Training LSTM (Syntax Only)...")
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
    run_experiment_lstm_large_vocab()
