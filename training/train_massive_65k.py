import json, random, torch, os
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# Import components
from prooffilter.fast_symbolic_filter import fast_symbolic_filter
from prooffilter.lightweight_dual_encoder import LightweightFilterTransformer, DataEncoder
from training.train_kfold import generate_contrastive_dataset

# Configuration
MASSIVE_FILE = "backend/raw/mathlib_massive_all.json"
CHUNK_SIZE = 5000  # Process 5k theorems at a time to stay under RAM limits
VOCAB_FILE = "models/universal_vocab.json"
CHECKPOINT = "models/massive_neural_filter.pth"

device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
print(f"Hardware Acceleration: {device}")

def build_universal_vocab():
    if os.path.exists(VOCAB_FILE):
        print(f"Universal Vocab already exists at {VOCAB_FILE}. Loading...")
        return json.load(open(VOCAB_FILE))
    
    print("CRITICAL PHASE 1: Scanning 65,000 theorems for Universal Vocab...")
    vocab = {"<PAD>": 0, "<UNK>": 1, "<CLS>": 2, "<SEP>": 3}
    idx = 4
    
    if not os.path.exists(MASSIVE_FILE):
        raise FileNotFoundError(f"Missing {MASSIVE_FILE}")
        
    with open(MASSIVE_FILE, "r") as f:
        data = json.load(f)
        for thm in data:
            # We scan the theorem statement and all proof steps
            text = thm.get("statement", "")
            for step in thm.get("proof_steps", []):
                text += " " + step.get("state_before", "") + " " + step.get("tactic", "")
            
            # Simple whitespace tokenizer for vocab building
            for word in text.replace('\n', ' ').split():
                if word not in vocab:
                    vocab[word] = idx
                    idx += 1
                # Memory safety cap on vocab size
                if len(vocab) >= 50000: break
            if len(vocab) >= 50000: break
            
    print(f"Vocab building complete. Total Uniq Tokens: {len(vocab)}")
    with open(VOCAB_FILE, 'w') as f:
        json.dump(vocab, f)
    return vocab

def train_massive():
    vocab = build_universal_vocab()
    encoder = DataEncoder(vocab, max_seq=128)
    
    # Initialize Model
    model = LightweightFilterTransformer(vocab_size=len(vocab), embed_dim=128, num_heads=4, num_layers=2).to(device)
    
    if os.path.exists(CHECKPOINT):
        model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
        print(f"Resumed training from checkpoint: {CHECKPOINT}")

    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    criterion = nn.MarginRankingLoss(margin=1.0)
    
    print("Loading Massive JSON into Memory...")
    with open(MASSIVE_FILE, "r") as f:
        all_thms = json.load(f)
    
    random.seed(42)
    random.shuffle(all_thms)
    print(f"Total Theorems to Process: {len(all_thms)}")

    # ── Chunk-wise Training Loop ──
    for start_idx in range(0, len(all_thms), CHUNK_SIZE):
        end_idx = min(start_idx + CHUNK_SIZE, len(all_thms))
        chunk = all_thms[start_idx : end_idx]
        chunk_id = start_idx // CHUNK_SIZE + 1
        
        print(f"\n[PART {chunk_id}] Processing Theorems {start_idx} to {end_idx}...")
        
        # 1. Extract valid steps out of these theorems
        valid_steps = []
        for thm in chunk:
            for step in thm.get("proof_steps", []):
                stmt = step.get("state_before", "")
                tac = step.get("tactic", "")
                if stmt and tac and "⊢" in stmt:
                    valid_steps.append((stmt, tac.strip()))
        
        if not valid_steps: continue
        print(f"  Extracted {len(valid_steps)} valid proof steps in this chunk.")
        
        # 2. Generate Adversarial Triplets (Adversarial mutation from train_kfold)
        print("  Generating Contrastive Triplets (Contrastive Strategy)...")
        triplets = generate_contrastive_dataset(valid_steps)
        
        # 3. Build Tensors for this Chunk
        print("  Encoding into Tensors...")
        g_in, g_seg, b_in, b_seg = [], [], [], []
        for s, g, b in triplets:
            ig, sg = encoder.encode(s, g)
            ib, sb = encoder.encode(s, b)
            # ig is [1, seq], we need [seq]
            g_in.append(ig.squeeze(0))
            g_seg.append(sg.squeeze(0))
            b_in.append(ib.squeeze(0))
            b_seg.append(sb.squeeze(0))

        loader = DataLoader(
            TensorDataset(torch.stack(g_in), torch.stack(g_seg), torch.stack(b_in), torch.stack(b_seg)), 
            batch_size=64, 
            shuffle=True
        )
        
        # 4. Train on this batch
        model.train()
        total_loss = 0
        print(f"  Starting Chunk Training Pulse...")
        
        for big, bsg, bib, bsb in loader:
            big, bsg, bib, bsb = big.to(device), bsg.to(device), bib.to(device), bsb.to(device)
            
            optimizer.zero_grad()
            out_good = model(big, bsg)
            out_bad = model(bib, bsb)
            
            # Ranking loss: Good > Bad
            loss = criterion(out_good, out_bad, torch.ones(out_good.size(0), 1, device=device))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        avg_loss = total_loss / len(loader)
        print(f"  Chunk {chunk_id} Complete | Avg Ranking Loss: {avg_loss:.4f}")
        
        # 5. Flush and Save Checkpoint after every chunk
        torch.save(model.state_dict(), CHECKPOINT)
        print(f"  Checkpoint saved to disk.")

    print("\n" + "="*50)
    print("  MASSIVE 65,000 THEOREM TRAINING COMPLETED SUCCESSFULLY")
    print("="*50)

if __name__ == "__main__":
    train_massive()
