import json, random, torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from prooffilter.lightweight_dual_encoder import LightweightFilterTransformer, DataEncoder
from training.train_kfold import load_kfold_data, generate_contrastive_dataset, build_vocab

device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
train_valid_samples = load_kfold_data()
random.seed(42)
train_valid_samples = random.sample(train_valid_samples, min(1000, len(train_valid_samples)))
full_dataset = generate_contrastive_dataset(train_valid_samples)
vocab = build_vocab(full_dataset)

encoder = DataEncoder(vocab, max_seq=128)
good_inputs, good_segments, bad_inputs, bad_segments = [], [], [], []
for stmt, good_tac, bad_tac in full_dataset:
    inp_g, seg_g = encoder.encode(stmt, good_tac)
    inp_b, seg_b = encoder.encode(stmt, bad_tac)
    good_inputs.append(inp_g.squeeze(0))
    good_segments.append(seg_g.squeeze(0))
    bad_inputs.append(inp_b.squeeze(0))
    bad_segments.append(seg_b.squeeze(0))

train_loader = DataLoader(TensorDataset(torch.stack(good_inputs), torch.stack(good_segments), torch.stack(bad_inputs), torch.stack(bad_segments)), batch_size=32, shuffle=True)
model = LightweightFilterTransformer(vocab_size=len(vocab), embed_dim=128, num_heads=4, num_layers=2).to(device)
criterion = nn.MarginRankingLoss(margin=1.0)
optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

print("Quick training...")
model.train()
for ep in range(2):
    for big, bsg, bib, bsb in train_loader:
        big, bsg, bib, bsb = big.to(device), bsg.to(device), bib.to(device), bsb.to(device)
        optimizer.zero_grad()
        out_good, out_bad = model(big, bsg), model(bib, bsb)
        target = torch.ones(out_good.size(), device=device)
        loss = criterion(out_good, out_bad, target)
        loss.backward()
        optimizer.step()

torch.save(model.state_dict(), "models/lightweight_dual_encoder_kfold_contrastive.pth")
print("Done!")
