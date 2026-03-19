import torch
import torch.nn as nn
import torch.optim as optim
import json
import random
import numpy as np
from sklearn.metrics import recall_score, roc_auc_score
from typing import List, Dict

# --- CONFIGURATION ---
VOCAB = ["PAD", "UNK", "intro", "intros", "simp", "assumption", "cases", "constructor", "repeat", "rfl", "rw", "specialize", "apply", "left", "right", "trivial", "induction"]
VOCAB_MAP = {word: i for i, word in enumerate(VOCAB)}
MAX_SEQ_LEN = 50
EMBEDDING_DIM = 32
HIDDEN_DIM = 64
BATCH_SIZE = 32
EPOCHS = 10

class ProofGRU(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim):
        super(ProofGRU, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.gru = nn.GRU(embedding_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x shape: (batch, seq_len)
        embedded = self.embedding(x) # (batch, seq_len, embed_dim)
        _, hidden = self.gru(embedded) # hidden shape: (1, batch, hidden_dim)
        out = self.fc(hidden.squeeze(0)) # (batch, 1)
        return self.sigmoid(out)

def tokenize_and_pad(tacs: List[str]):
    ALIASES = {"rewrite": "rw", "intros": "intro", "repeat": "repeat"}
    tokens = []
    for t in tacs:
        head = t.strip().strip('()').split()[0].lower()
        head = ALIASES.get(head, head)
        tokens.append(VOCAB_MAP.get(head, VOCAB_MAP["UNK"]))
    
    # Truncate or Pad
    if len(tokens) > MAX_SEQ_LEN:
        tokens = tokens[:MAX_SEQ_LEN]
    else:
        tokens = tokens + [VOCAB_MAP["PAD"]] * (MAX_SEQ_LEN - len(tokens))
    return tokens

def load_dataset(path):
    data = []
    with open(path) as f:
        for line in f:
            entry = json.loads(line)
            tokens = tokenize_and_pad(entry["raw_tactics"])
            data.append((torch.tensor(tokens), torch.tensor([float(entry["label"])])))
    return data

def main():
    print("Loading data for GRU Baseline...")
    # Use the expanded massive dataset for a fair evaluation
    all_data = load_dataset("dataset_mutation_expanded_clean.jsonl")
    random.seed(42)
    random.shuffle(all_data)
    
    split = int(0.8 * len(all_data))
    train_data = all_data[:split]
    test_data = all_data[split:]
    
    model = ProofGRU(len(VOCAB), EMBEDDING_DIM, HIDDEN_DIM)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCELoss()
    
    print(f"Training GRU on {len(train_data)} samples...")
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        random.shuffle(train_data)
        for i in range(0, len(train_data), BATCH_SIZE):
            batch = train_data[i:i+BATCH_SIZE]
            X = torch.stack([x for x, y in batch])
            y = torch.stack([y for x, y in batch])
            
            optimizer.zero_grad()
            pred = model(X)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {total_loss/(len(train_data)/BATCH_SIZE):.4f}")

    # Evaluation
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for x, y in test_data:
            pred = model(x.unsqueeze(0)).item()
            all_preds.append(pred)
            all_labels.append(y.item())
    
    auc = roc_auc_score(all_labels, all_preds)
    # Binary predictions for recall at 0.5 threshold
    bin_preds = [1 if p > 0.5 else 0 for p in all_preds]
    recall = recall_score(all_labels, bin_preds)
    
    print("\n--- GRU Baseline Results ---")
    print(f"ROC-AUC: {auc:.4f}")
    print(f"Recall (at 0.5): {recall:.4f}")
    
    # Save model for future comparison
    torch.save(model.state_dict(), "gatekeeper_gru_baseline.pth")
    print("Model saved to gatekeeper_gru_baseline.pth")

if __name__ == "__main__":
    main()
