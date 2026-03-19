import os
import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import time

# --- CONFIG ---
DATA_PATH = "data/processed/dataset_step_v2.jsonl"
VOCAB_PATH = "data/vocab/vocab_transformer_massive.json"
CHECKPOINT_DIR = "checkpoints/v2_honest"
EMBED_DIM = 256
NUM_HEADS = 8
NUM_LAYERS = 4
BATCH_SIZE = 32
EPOCHS = 3
LR = 1e-4

class StepLevelDataset(Dataset):
    def __init__(self, data_path, vocab):
        self.data_path = data_path
        self.vocab = vocab
        # Pre-count lines for __len__ without loading
        print("Indexing dataset...")
        with open(data_path, 'r') as f:
            self.total = sum(1 for _ in f)
        print(f"Dataset indexed: {self.total} samples.")

    def __len__(self):
        return self.total

    def __getitem__(self, idx):
        # This is slow for random access but okay for sequential training 
        # Better: small cache or binary format. For now, we'll use linecache or simple open.
        import linecache
        line = linecache.getline(self.data_path, idx + 1)
        item = json.loads(line)
        
        s_tokens = [self.vocab.get(t, 1) for t in item['state'].split()][:128]
        t_tokens = [self.vocab.get(t, 1) for t in item['tactic'].split()][:32]
        
        full_seq = [3] + s_tokens + [2] + t_tokens + [2]
        return torch.tensor(full_seq, dtype=torch.long), torch.tensor(item['label'], dtype=torch.float)

def collate_fn(batch):
    sequences, labels = zip(*batch)
    padded_seqs = pad_sequence(sequences, batch_first=True, padding_value=0)
    return padded_seqs, torch.stack(labels)

class ProofFilterV2(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_heads, num_layers):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.pos_emb = nn.Parameter(torch.zeros(1, 512, embed_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, 
            dim_feedforward=embed_dim*4, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(embed_dim, 1)

    def forward(self, x):
        emb = self.embedding(x) + self.pos_emb[:, :x.size(1), :]
        mask = (x == 0)
        out = self.transformer(emb, src_key_padding_mask=mask)
        # Prediction from [CLS] token at index 0
        return self.fc(out[:, 0, :])

def train():
    if not os.path.exists(CHECKPOINT_DIR): os.makedirs(CHECKPOINT_DIR)
    
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")

    with open(VOCAB_PATH, 'r') as f:
        vocab = json.load(f)

    full_dataset = StepLevelDataset(DATA_PATH, vocab)
    
    # Split
    train_size = int(0.9 * len(full_dataset))
    test_size = len(full_dataset) - train_size
    train_ds, test_ds = torch.utils.data.random_split(full_dataset, [train_size, test_size])
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    model = ProofFilterV2(len(vocab), EMBED_DIM, NUM_HEADS, NUM_LAYERS).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    criterion = nn.BCEWithLogitsLoss()

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        for i, (x, y) in enumerate(train_loader):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x).squeeze()
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
            if i % 100 == 0:
                print(f"Epoch {epoch} | Batch {i}/{len(train_loader)} | Loss: {loss.item():.4f}")

        # Evaluation
        model.eval()
        tp, fp, tn, fn = 0, 0, 0, 0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x).squeeze()
                preds = (torch.sigmoid(logits) > 0.5).float()
                
                tp += ((preds == 1) & (y == 1)).sum().item()
                fp += ((preds == 1) & (y == 0)).sum().item()
                tn += ((preds == 0) & (y == 0)).sum().item()
                fn += ((preds == 0) & (y == 1)).sum().item()

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        print(f"End of Epoch {epoch} | Prec: {precision:.3f} | Rec: {recall:.3f}")
        torch.save(model.state_dict(), f"{CHECKPOINT_DIR}/prooffilter_v2_epoch_{epoch}.pth")

if __name__ == "__main__":
    train()
