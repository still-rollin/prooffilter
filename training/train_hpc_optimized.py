import os
import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import time
import glob

# --- HPC CONFIG ---
EMBED_DIM = 512       # Increased from 256 for more capacity
NUM_HEADS = 8
NUM_LAYERS = 8        # Doubled from 4 layers to deep Transformer
BATCH_SIZE = 512      # High throughput for GPU
EPOCHS = 10
LR = 5e-5             # Slightly lower for more stability on larger model
NUM_WORKERS = 8       # Match your us-per-task=8
VOCAB_SIZE = 30000

class MathlibMassiveDataset(Dataset):
    def __init__(self, data_path, vocab):
        self.samples = []
        # Load all shards (assuming massive data is sharded)
        for shard in glob.glob(os.path.join(data_path, "shard_*.json")):
            with open(shard, 'r') as f:
                self.samples.extend(json.load(f))
        
        # If not sharded, load the main file
        if not self.samples and os.path.exists(data_path):
            with open(data_path, 'r') as f:
                self.samples = json.load(f)
        
        self.vocab = vocab
        print(f"Loaded {len(self.samples)} samples for HPC training.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        # Encode State + Tactic (CLS ... SEP ... SEP)
        # Assuming the state is a string and tactic is a string
        tokens = [self.vocab.get(t, 1) for t in item['state'].split()] + [2] + \
                 [self.vocab.get(t, 1) for t in item['tactic'].split()]
        tokens = tokens[:512] # Context window
        # Padding
        padding = [0] * (512 - len(tokens))
        x = torch.tensor(tokens + padding, dtype=torch.long)
        y = torch.tensor(item['label'], dtype=torch.float)
        return x, y

class FilterTransformerHPC(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_heads, num_layers):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.pos_emb = nn.Parameter(torch.zeros(1, 512, embed_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, 
            nhead=num_heads, 
            dim_feedforward=embed_dim*4, 
            batch_first=True,
            dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(embed_dim, 1)

    def forward(self, x):
        emb = self.embedding(x) + self.pos_emb[:, :x.size(1), :]
        mask = (x == 0)
        out = self.transformer(emb, src_key_padding_mask=mask)
        # Take CLS token (index 0)
        return self.fc(out[:, 0, :])

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")
    
    with open("vocab.json", 'r') as f:
        vocab = json.load(f)

    # dataset_path can be a folder of shards or a single file
    dataset = MathlibMassiveDataset("mathlib_massive_train.json", vocab)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)

    model = FilterTransformerHPC(VOCAB_SIZE, EMBED_DIM, NUM_HEADS, NUM_LAYERS).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    criterion = nn.BCEWithLogitsLoss()

    model.train()
    for epoch in range(EPOCHS):
        total_loss = 0
        start = time.time()
        for batch_idx, (x, y) in enumerate(loader):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x).squeeze()
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
            if batch_idx % 100 == 0:
                print(f"Epoch {epoch} | Batch {batch_idx}/{len(loader)} | Loss: {loss.item():.4f}")

        avg_loss = total_loss / len(loader)
        elapsed = time.time() - start
        print(f"End of Epoch {epoch} | Avg Loss: {avg_loss:.4f} | Time: {elapsed:.2f}s")
        
        # Save checkpoint
        torch.save(model.state_dict(), f"checkpoints/prooffilter_hpc_epoch_{epoch}.pth")

if __name__ == "__main__":
    if not os.path.exists("checkpoints"): os.makedirs("checkpoints")
    train()
