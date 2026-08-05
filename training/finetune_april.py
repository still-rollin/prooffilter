import torch, json, time, os
from torch.utils.data import Dataset, DataLoader
from prooffilter.lightweight_dual_encoder import LightweightFilterTransformer, DataEncoder

# CONFIG
MODEL_PATH = "models/massive_neural_filter.pth"
VOCAB_FILE = "models/universal_vocab.json"
DATA_FILE = "datasets/april/contrastive_april.json"
EPOCHS = 3 # Reducing to 3 for sanity and faster feedback
LR = 5e-5

device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

class AprilContrastiveDataset(Dataset):
    def __init__(self, data, encoder):
        self.data = data
        self.encoder = encoder
        
    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, idx):
        item = self.data[idx]
        # Positive Pair
        pos_id, pos_seg = self.encoder.encode(item["context"], item["positive"])
        # Negative Pair
        neg_id, neg_seg = self.encoder.encode(item["context"], item["negative"])
        # IDs/SEGs are [1, SeqLen] from encoder, squeezing to [SeqLen]
        return pos_id.squeeze(0), pos_seg.squeeze(0), neg_id.squeeze(0), neg_seg.squeeze(0)

def fine_tune_on_april():
    with open(VOCAB_FILE) as f: vocab = json.load(f)
    with open(DATA_FILE) as f: data = json.load(f)
    
    encoder = DataEncoder(vocab)
    model = LightweightFilterTransformer(len(vocab)).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    
    dataset = AprilContrastiveDataset(data, encoder)
    # DataLoader with batch_size=1 to avoid padding issues
    loader = DataLoader(dataset, batch_size=1, shuffle=True)
    
    print(f"🔥 Starting APRIL Fine-tuning (20k pairs, {EPOCHS} Epochs)...")
    
    for epoch in range(EPOCHS):
        total_loss = 0
        start = time.time()
        for i, (p_id, p_seg, n_id, n_seg) in enumerate(loader):
            optimizer.zero_grad()
            
            # Now inputs are [1, SeqLen] which matches model's [B, SeqLen]
            p_score = model(p_id.to(device), p_seg.to(device))
            n_score = model(n_id.to(device), n_seg.to(device))
            
            label = torch.ones(1).to(device)
            loss = torch.nn.functional.margin_ranking_loss(p_score.view(1), n_score.view(1), label, margin=0.1)
            
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
            if i % 1000 == 0:
                print(f"Epoch {epoch} | Step {i} | Loss: {loss.item():.4f}")
                
        avg_loss = total_loss / len(loader)
        print(f"✅ Epoch {epoch} Done | Avg Loss: {avg_loss:.4f} | Time: {time.time()-start:.1f}s")
        
    torch.save(model.state_dict(), "models/massive_neural_filter_v6_april.pth")
    print("🎯 Fine-tuning Complete! Saved as massive_neural_filter_v6_april.pth")

if __name__ == "__main__":
    fine_tune_on_april()
