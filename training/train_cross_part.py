import json, random, torch, os
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from prooffilter.lightweight_cross_encoder import CrossEncoderFilterTransformer
from training.train_kfold import generate_contrastive_dataset

# Configuration
MASSIVE_FILE = "backend/raw/mathlib_massive_all.json"
VOCAB_FILE = "models/universal_vocab.json"
CHECKPOINT = "models/cross_encoder_pulse.pth"
MAX_SEQ = 256 # Cross-encoder needs more space for joint string
CHUNK_SIZE = 5000 

device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

class CrossDataEncoder:
    def __init__(self, vocab, max_seq=256):
        self.vocab = vocab
        self.max_seq = max_seq
        
    def encode(self, state, tactic):
        # Concatenate: [CLS] State [SEP] Tactic [SEP]
        tokens = ["<CLS>"] + state.replace('\n',' ').split() + ["<SEP>"] + tactic.split() + ["<SEP>"]
        ids = [self.vocab.get(t, self.vocab["<UNK>"]) for t in tokens]
        
        # Truncate
        if len(ids) > self.max_seq: ids = ids[:self.max_seq]
        
        mask = [False]*len(ids)
        # Pad
        if len(ids) < self.max_seq:
            mask += [True]*(self.max_seq - len(ids))
            ids += [self.vocab["<PAD>"]]*(self.max_seq - len(ids))
            
        return torch.tensor(ids, dtype=torch.long), torch.tensor(mask, dtype=torch.bool)

def train_cross():
    vocab = json.load(open(VOCAB_FILE))
    encoder = CrossDataEncoder(vocab, max_seq=MAX_SEQ)
    
    # 4 Layers Cross Encoder (More depth for joint attention)
    model = CrossEncoderFilterTransformer(vocab_size=len(vocab), num_layers=4).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4)
    criterion = nn.MarginRankingLoss(margin=1.0)
    
    print("Loading 65k Theorems for Cross-Validation (Sampled Chunks)...")
    all_thms = json.load(open(MASSIVE_FILE))
    random.shuffle(all_thms)
    
    # Train only 3 Chunks as requested
    for i in range(3):
        chunk = all_thms[i*CHUNK_SIZE : (i+1)*CHUNK_SIZE]
        print(f"\n[CROSS PART {i+1}] Theorems {i*CHUNK_SIZE} to {(i+1)*CHUNK_SIZE}...")
        
        valid_steps = []
        for thm in chunk:
            for step in thm.get("proof_steps", []):
                s, t = step.get("state_before", ""), step.get("tactic", "")
                if s and t and "⊢" in s:
                    valid_steps.append((s, t.strip()))
        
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
            
            # Forward pass is Joint
            sg = model(ig, mg) # Good score
            sb = model(ib, mb) # Bad score
            
            loss = criterion(sg, sb, torch.ones(ig.size(0), 1, device=device))
            loss.backward()
            optimizer.step()
            
            if idx % 100 == 0:
                print(f"  Step {idx}/{len(loader)} | Loss: {loss.item():.4f}")
        
        torch.save(model.state_dict(), CHECKPOINT)
        print(f"Chunk {i+1} saved.")

if __name__ == "__main__":
    train_cross()
