import json
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils.rnn import pad_sequence
from collections import Counter
from sklearn.metrics import classification_report, accuracy_score
import numpy as np

# --- CONFIGURATION ---
DATA_FILE = "minif2f_formatted.json" # Use the raw MiniF2F file
BATCH_SIZE = 16
EPOCHS = 10
EMBED_DIM = 64
HIDDEN_DIM = 64
LR = 0.005

VOCAB = {"intro", "intros", "exact", "apply", "have", "simp", "rw", "rfl", "linarith", "ring", "norm_num", "cases", "induction"}

def load_minif2f():
    print(f"Loading {DATA_FILE}...")
    try:
        with open(DATA_FILE, 'r') as f:
            data = json.load(f)
    except: return []
    
    samples = []
    for item in data:
        # Valid Proof
        proof = item.get("proof", "")
        if len(proof) > 5:
            samples.append({"proof": proof, "label": 1})
            
            # Invalid (Corrupted)
            words = proof.split()
            if len(words) > 3:
                random.shuffle(words)
                samples.append({"proof": " ".join(words), "label": 0})
                
    random.shuffle(samples)
    print(f"Generated {len(samples)} MiniF2F samples (50/50 Balanced).")
    return samples

class SimpleTokenizer:
    def __init__(self):
        self.token2idx = {"<PAD>": 0, "<UNK>": 1}
        for v in VOCAB: self.token2idx[v] = len(self.token2idx)
        
    def encode(self, text):
        tokens = text.replace(';', ' ').replace('[', ' ').replace(']', ' ').split()
        return [self.token2idx.get(t, 1) for t in tokens]

class SimpleLSTM(nn.Module):
    def __init__(self, vocab, embed, hidden):
        super().__init__()
        self.emb = nn.Embedding(vocab, embed, padding_idx=0)
        self.lstm = nn.LSTM(embed, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, 1)
    def forward(self, x):
        _, (h, _) = self.lstm(self.emb(x))
        return self.fc(h[-1])

def run_debug_experiment():
    data = load_minif2f()
    if not data: return
    
    # DEBUG: Show Data
    print("\n--- DATA CHECK ---")
    print(f"Sample 0 (Label {data[0]['label']}): {data[0]['proof']}")
    print(f"Sample 1 (Label {data[1]['label']}): {data[1]['proof']}")
    
    tok = SimpleTokenizer()
    # DEBUG: Show Tokens
    print("\n--- TOKEN CHECK ---")
    print(f"Encoded 0: {tok.encode(data[0]['proof'])}")
    
    split = int(0.8 * len(data))
    train, test = data[:split], data[split:]
    
    model = SimpleLSTM(len(tok.token2idx), EMBED_DIM, HIDDEN_DIM)
    opt = optim.Adam(model.parameters(), lr=LR)
    crit = nn.BCEWithLogitsLoss()
    
    print("\n--- TRAINING ---")
    for epoch in range(EPOCHS):
        total_loss = 0
        model.train()
        random.shuffle(train)
        
        for i in range(0, len(train), BATCH_SIZE):
            batch = train[i:i+BATCH_SIZE]
            seqs = [torch.tensor(tok.encode(d["proof"]), dtype=torch.long) for d in batch]
            # Handle empty
            seqs = [s if len(s)>0 else torch.tensor([0], dtype=torch.long) for s in seqs]
            padded = pad_sequence(seqs, batch_first=True, padding_value=0)
            target = torch.tensor([d["label"] for d in batch], dtype=torch.float32)
            
            opt.zero_grad()
            out = model(padded).squeeze()
            if out.ndim==0: out = out.unsqueeze(0) # Scalar fix
            if out.shape != target.shape: out = out.view_as(target)
            
            loss = crit(out, target)
            loss.backward()
            opt.step()
            total_loss += loss.item()
            
        print(f"Epoch {epoch+1}: Loss {total_loss / (len(train)//BATCH_SIZE + 1):.4f}")
        
    print("\n--- EVALUATION ---")
    model.eval()
    preds, truths = [], []
    sig = nn.Sigmoid()
    
    with torch.no_grad():
        for i in range(0, len(test), BATCH_SIZE):
            batch = test[i:i+BATCH_SIZE]
            seqs = [torch.tensor(tok.encode(d["proof"]), dtype=torch.long) for d in batch]
            seqs = [s if len(s)>0 else torch.tensor([0], dtype=torch.long) for s in seqs]
            padded = pad_sequence(seqs, batch_first=True, padding_value=0)
            target = torch.tensor([d["label"] for d in batch], dtype=torch.float32)
            
            out = sig(model(padded).squeeze())
            if out.ndim==0: out = out.unsqueeze(0)
            if out.shape != target.shape: out = out.view_as(target)
            
            p = (out > 0.5).float().tolist()
            if isinstance(p, float): p = [p]
            preds.extend(p)
            truths.extend(target.tolist())
            
    print(classification_report(truths, preds, target_names=["Invalid", "Valid"]))

if __name__ == "__main__":
    run_debug_experiment()
