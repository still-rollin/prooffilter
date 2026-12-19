import json, random, torch, os
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from prooffilter.lightweight_cross_encoder import CrossEncoderFilterTransformer
from training.train_kfold import generate_contrastive_dataset

# Configuration
MASSIVE_FILE = "backend/raw/mathlib_massive_all.json"
VOCAB_FILE = "models/universal_vocab.json"
CHECKPOINT = "models/cross_encoder_massive_65k.pth" # NEW FILENAME FOR MASSIVE MODEL
MAX_SEQ = 256
CHUNK_SIZE = 5000 

device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

class CrossDataEncoder:
    def __init__(self, vocab, max_seq=256):
        self.vocab = vocab
        self.max_seq = max_seq
        
    def encode(self, state, tactic):
        tokens = ["<CLS>"] + state.replace('\n',' ').split() + ["<SEP>"] + tactic.split() + ["<SEP>"]
        ids = [self.vocab.get(t, self.vocab["<UNK>"]) for t in tokens]
        if len(ids) > self.max_seq: ids = ids[:self.max_seq]
        mask = [False]*len(ids)
        if len(ids) < self.max_seq:
            mask += [True]*(self.max_seq - len(ids))
            ids += [self.vocab["<PAD>"]]*(self.max_seq - len(ids))
        return torch.tensor(ids, dtype=torch.long), torch.tensor(mask, dtype=torch.bool)

def train_massive_cross():
    vocab = json.load(open(VOCAB_FILE))
    encoder = CrossDataEncoder(vocab, max_seq=MAX_SEQ)
    
    # Init 4-layer model
    model = CrossEncoderFilterTransformer(vocab_size=len(vocab), num_layers=4).to(device)
    
    # Load previous 15k checkpoint if exists
    if os.path.exists("models/cross_encoder_pulse.pth"):
        print("Resuming from 15k Checkpoint...")
        model.load_state_dict(torch.load("models/cross_encoder_pulse.pth", map_location=device))
        
    optimizer = optim.AdamW(model.parameters(), lr=1e-5) # Lower LR for massive scale stability
    criterion = nn.MarginRankingLoss(margin=1.0)
    
    print("Loading FULL 65k Mathlib Dataset...")
    all_thms = json.load(open(MASSIVE_FILE))
    random.shuffle(all_thms)
    
    total_theorems = len(all_thms)
    num_chunks = (total_theorems // CHUNK_SIZE) + 1
    
    for i in range(num_chunks):
        start_idx = i * CHUNK_SIZE
        end_idx = min((i + 1) * CHUNK_SIZE, total_theorems)
        if start_idx >= total_theorems: break
        
        chunk = all_thms[start_idx : end_idx]
        print(f"\n[MASSIVE CROSS CHUNK {i+1}/{num_chunks}] Theorems {start_idx} to {end_idx}...")
        
        valid_steps = []
        for thm in chunk:
            for step in thm.get("proof_steps", []):
                s, t = step.get("state_before", ""), step.get("tactic", "")
                if s and t and "⊢" in s:
                    valid_steps.append((s, t.strip()))
        
        if not valid_steps: continue
        
        triplets = generate_contrastive_dataset(valid_steps)
        ids_g, masks_g, ids_b, masks_b = [], [], [], []
        for s, g, b in triplets:
            ig, mg = encoder.encode(s, g)
            ib, mb = encoder.encode(s, b)
            ids_g.append(ig); masks_g.append(mg)
            ids_b.append(ib); masks_b.append(mb)
            
        loader = DataLoader(TensorDataset(torch.stack(ids_g), torch.stack(masks_g), 
                                         torch.stack(ids_b), torch.stack(masks_b)), 
                           batch_size=32, shuffle=True)
        
        model.train()
        for idx, (ig, mg, ib, mb) in enumerate(loader):
            ig, mg, ib, mb = ig.to(device), mg.to(device), ib.to(device), mb.to(device)
            optimizer.zero_grad()
            sg = model(ig, mg) # Good
            sb = model(ib, mb) # Bad
            loss = criterion(sg, sb, torch.ones(ig.size(0), 1, device=device))
            loss.backward()
            optimizer.step()
            
            if idx % 100 == 0:
                print(f"  Step {idx}/{len(loader)} | Loss: {loss.item():.4f}")
        
        # Periodic Save
        torch.save(model.state_dict(), CHECKPOINT)
        print(f"Progress checkpoint saved: {CHECKPOINT}")

if __name__ == "__main__":
    train_massive_cross()
