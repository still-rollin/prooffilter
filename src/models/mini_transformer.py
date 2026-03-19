import json
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils.rnn import pad_sequence
from collections import Counter

# --- CONFIG ---
DATA_FILE = "mathlib_massive_all.json" # Ensure this exists
MAX_SAMPLES = 1000  # Small number for quick testing
BATCH_SIZE = 16
EPOCHS = 5
EMBED_DIM = 64

# --- 1. DATA LOADING & TOKENIZATION ---
def load_and_process_data():
    print("Loading data...")
    # Mock data loading if file missing for demo purposes
    try:
        with open(DATA_FILE, "r") as f:
            # Check if file is large, if so read line by line or just a subset
            # For this MWE we assume it's loadable or we just read a bit
             # But the user has mathlib_massive_all.json, let's try to read it carefully
            # if it's too big this might crash. 
            # safe approach: read first N lines if it's jsonl, but it's json.
            # Assuming standard json load is fine as per other scripts.
            raw_data = json.load(f)
    except FileNotFoundError:
        print("Data file not found. Generating dummy data for demonstration.")
        raw_data = [{"proof_steps": [{"state_before": "a = b", "tactic": "rw [h]"}]}] * 100
    except Exception as e:
        print(f"Error loading data: {e}. Generating dummy data.")
        raw_data = [{"proof_steps": [{"state_before": "a = b", "tactic": "rw [h]"}]}] * 100

    dataset = []
    vocab_counts = Counter()
    
    print(f"Processing data (Max {MAX_SAMPLES} samples)...")
    count = 0
    # shuffle raw data to get variety if we only take 1000
    random.shuffle(raw_data)
    
    for thm in raw_data:
        for step in thm.get('proof_steps', []):
            state = step['state_before']
            tactic = step['tactic']
            
            # Simple Tokenization
            s_tokens = state.replace('\n', ' ').split()
            t_tokens = tactic.replace(';', ' ').split()
            vocab_counts.update(s_tokens)
            vocab_counts.update(t_tokens)
            
            # Positive Sample
            dataset.append((state, tactic, 1.0))
            
            # Negative Sample (Simple Shuffle)
            bad_tokens = t_tokens[:]
            if len(bad_tokens) > 0:
                random.shuffle(bad_tokens)
            else:
                bad_tokens = ["sorry"]
            dataset.append((state, " ".join(bad_tokens), 0.0))
            
            count += 1
            if count >= MAX_SAMPLES: break
        if count >= MAX_SAMPLES: break
            
    # Build Vocab
    vocab = {"<PAD>": 0, "<UNK>": 1, "<CLS>": 2, "<SEP>": 3}
    for word, _ in vocab_counts.most_common(5000):
        vocab[word] = len(vocab)
        
    return dataset, vocab

# --- 2. MODEL ---
class MiniTransformer(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, EMBED_DIM, padding_idx=0)
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=EMBED_DIM, nhead=4, batch_first=True), 
            num_layers=2
        )
        self.fc = nn.Linear(EMBED_DIM, 1)
        
    def forward(self, x):
        # x: [batch, seq_len]
        mask = (x == 0)
        emb = self.embedding(x)
        out = self.transformer(emb, src_key_padding_mask=mask)
        # Pool [CLS] token (index 0)
        return self.fc(out[:, 0, :])

# --- 3. TRAINING LOOP ---
def train():
    data, vocab = load_and_process_data()
    print(f"Vocab Size: {len(vocab)}, Samples: {len(data)}")
    
    # Simple Collate Function
    def collate(batch):
        inputs = []
        labels = []
        for state, tactic, label in batch:
            # Encode: [CLS] State [SEP] Tactic
            seq = [2] + [vocab.get(t, 1) for t in state.replace('\n', ' ').split()] + [3] + [vocab.get(t, 1) for t in tactic.replace(';', ' ').split()]
            inputs.append(torch.tensor(seq[:128], dtype=torch.long)) # Truncate
            labels.append(label)
        return pad_sequence(inputs, batch_first=True, padding_value=0), torch.tensor(labels, dtype=torch.float32)

    loader = torch.utils.data.DataLoader(data, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate)
    model = MiniTransformer(len(vocab))
    opt = optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.BCEWithLogitsLoss()
    
    print("Starting Training...")
    for epoch in range(EPOCHS):
        total_loss = 0
        for X, y in loader:
            opt.zero_grad()
            pred = model(X).squeeze()
            if pred.ndim == 0: pred = pred.unsqueeze(0) # Handle batch size 1
            if pred.shape != y.shape: pred = pred.view_as(y)
            
            loss = crit(pred, y)
            loss.backward()
            opt.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}: Loss {total_loss/len(loader):.4f}")

if __name__ == "__main__":
    train()
