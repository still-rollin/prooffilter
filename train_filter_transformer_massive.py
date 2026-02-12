import json
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils.rnn import pad_sequence
from collections import Counter
import time
import os
import math

# --- CONFIGURATION ---
DATA_FILE = "mathlib_massive_all.json"
VOCAB_FILE = "vocab_transformer_massive.json"
MODEL_FILE = "model_transformer_massive.pth"
CHECKPOINT_DIR = "checkpoints"

BATCH_SIZE = 64
EPOCHS = 5
EMBED_DIM = 256
NUM_HEADS = 8
NUM_LAYERS = 4
MAX_SEQ_LEN = 512
VOCAB_SIZE = 30000 
LR = 0.0003

# --- 1. VOCABULARY BUILDER ---
def build_vocab():
    if os.path.exists(VOCAB_FILE):
        print(f"Loading existing vocab from {VOCAB_FILE}...")
        with open(VOCAB_FILE, 'r') as f:
            return json.load(f)
            
    print("Building Vocabulary (Scanning Massive Dataset)...")
    counts = Counter()
    
    # We need to scan the JSON streamingly if possible, but standard json.load loads all.
    # Given 1GB file, loading all is fine on most machines (takes ~4GB RAM).
    try:
        with open(DATA_FILE, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        print(f"Error loading data: {e}")
        return {}

    # Scan
    print(f"Scanning {len(data)} theorems...")
    for thm in data:
        for step in thm['proof_steps']:
            # Tokenize simply by splitting
            state_tokens = step['state_before'].replace('\n', ' ').split()
            tactic_tokens = step['tactic'].replace(';', ' ').replace('[', ' ').replace(']', ' ').split()
            counts.update(state_tokens)
            counts.update(tactic_tokens)
            
    # Select Top N
    vocab = {"<PAD>": 0, "<UNK>": 1, "<SEP>": 2, "<CLS>": 3}
    print(f"Total unique tokens found: {len(counts)}")
    
    for token, _ in counts.most_common(VOCAB_SIZE - 4):
        vocab[token] = len(vocab)
        
    print(f"Built Vocab: {len(vocab)} tokens.")
    with open(VOCAB_FILE, 'w') as f:
        json.dump(vocab, f)
        
    return vocab

# --- 2. DATASET ---
class MassiveDataset(torch.utils.data.IterableDataset):
    def __init__(self, data_file, vocab, infinite=False):
        self.data_file = data_file
        self.vocab = vocab
        self.infinite = infinite
        
        # Pre-load data to memory for speed (if RAM allows)
        # If RAM issues, we would implement stream reading.
        # 300k samples is small enough for memory usually.
        with open(data_file, 'r', encoding='utf-8') as f:
            self.raw_data = json.load(f)
        random.shuffle(self.raw_data)
        
    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        
        # Valid Tactic List for Corruption
        # We collect all valid tactics first? No, too slow.
        # Just pick random words from vocab that look like tactics?
        # Better: Use a small list of known valid tactics for swapping.
        common_tactics = ["simp", "rw", "apply", "exact", "intro", "cases", "linarith", "ring", "norm_num", "have", "let", "refine"]
        
        start = 0
        end = len(self.raw_data)
        
        # Partition for workers
        if worker_info is not None: 
            per_worker = int(math.ceil((end - start) / float(worker_info.num_workers)))
            worker_id = worker_info.id
            start = start + worker_id * per_worker
            end = min(start + per_worker, end)
            
        dataset_iter = iter(self.raw_data[start:end])
        
        while True:
            try:
                thm = next(dataset_iter)
            except StopIteration:
                if self.infinite:
                    random.shuffle(self.raw_data)
                    dataset_iter = iter(self.raw_data[start:end])
                    continue
                else:
                    break
                    
            for step in thm['proof_steps']:
                state = step['state_before']
                tactic = step['tactic']
                
                if len(tactic) < 3: continue
                
                # Emit Valid
                yield self.encode(state, tactic), 1.0
                
                # Emit Invalid (Corruption: Semantic Swap)
                # 50% chance of random keyword swap
                # 50% chance of shuffling args
                
                bad_tac = tactic
                if random.random() < 0.5:
                    # Keyword Swap
                    tokens = tactic.split()
                    if tokens:
                        tokens[0] = random.choice(common_tactics)
                        bad_tac = " ".join(tokens)
                else:
                    # Token Shuffle
                    tokens = tactic.split()
                    if len(tokens) > 2:
                        random.shuffle(tokens)
                        bad_tac = " ".join(tokens)
                        
                if bad_tac != tactic:
                    yield self.encode(state, bad_tac), 0.0

    def encode(self, state, tactic):
        # [CLS] State [SEP] Tactic
        s_tokens = [self.vocab.get(t, 1) for t in state.replace('\n', ' ').split()][:256] # Increased from 128
        t_tokens = [self.vocab.get(t, 1) for t in tactic.replace(';', ' ').split()][:64]
        return ([3] + s_tokens + [2] + t_tokens + [2])[:MAX_SEQ_LEN]

# --- 3. MODEL ---
class FilterTransformer(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_heads, num_layers):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.pos_emb = nn.Embedding(512, embed_dim)
        
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, dim_feedforward=embed_dim*4, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(embed_dim, 1)
        
    def forward(self, x):
        b, l = x.shape
        pos = torch.arange(l, device=x.device).unsqueeze(0).expand(b, l)
        emb = self.embedding(x) + self.pos_emb(pos)
        
        mask = (x == 0)
        out = self.transformer(emb, src_key_padding_mask=mask)
        return self.fc(out[:, 0, :])

# --- 4. TRAINING LOOP ---
def train():
    if not os.path.exists(CHECKPOINT_DIR): os.makedirs(CHECKPOINT_DIR)
    
    vocab = build_vocab()
    print("Vocab Ready.")
    
    dataset = MassiveDataset(DATA_FILE, vocab)
    def collate_fn(batch):
        # batch is list of tuples (X, y)
        seqs = [torch.tensor(item[0], dtype=torch.long) for item in batch]
        labels = torch.tensor([item[1] for item in batch], dtype=torch.float32)
        padded_seqs = pad_sequence(seqs, batch_first=True, padding_value=0)
        return padded_seqs, labels

    dataloader = torch.utils.data.DataLoader(dataset, batch_size=BATCH_SIZE, num_workers=0, collate_fn=collate_fn)
    
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using Device: {device}")
    
    model = FilterTransformer(len(vocab), EMBED_DIM, NUM_HEADS, NUM_LAYERS).to(device)
    
    # Load checkpoint if exists
    start_epoch = 0
    if os.path.exists(MODEL_FILE):
        print(f"Loading checkpoint {MODEL_FILE}...")
        try:
            model.load_state_dict(torch.load(MODEL_FILE))
            print("Loaded model.")
        except: pass
        
    opt = optim.AdamW(model.parameters(), lr=LR)
    crit = nn.BCEWithLogitsLoss()
    
    print("Starting Massive Training...")
    model.train()
    
    for epoch in range(start_epoch, EPOCHS):
        total_loss = 0
        steps = 0
        start_time = time.time()
        
        for i, (X_batch, y_batch) in enumerate(dataloader):
            # Already padded by collate_fn
            # Move to Device
            padded_X = X_batch.to(device)
            y = y_batch.to(device)

            
            opt.zero_grad()
            out = model(padded_X).squeeze()
            if out.shape != y.shape: out = out.view_as(y)
            loss = crit(out, y)
            loss.backward()
            opt.step()
            
            total_loss += loss.item()
            steps += 1
            
            if steps % 100 == 0:
                print(f"Epoch {epoch+1} | Step {steps} | Loss {loss.item():.4f}")
                
        avg_loss = total_loss / steps if steps > 0 else 0
        print(f"=== EPOCH {epoch+1} COMPLETE === Loss: {avg_loss:.4f} | Time: {time.time()-start_time:.1f}s")
        
        # Save Checkpoint
        torch.save(model.state_dict(), f"{CHECKPOINT_DIR}/model_epoch_{epoch+1}.pth")
        torch.save(model.state_dict(), MODEL_FILE)
        
    print("Training Complete.")

if __name__ == "__main__":
    train()
