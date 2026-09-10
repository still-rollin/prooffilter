"""Fine-tune V9-v2 -> V9-v4 on the larger, V9-v2-scored domain-matched
DeepSeek cross-theorem hard negatives (mine_hard_negatives_v4.py).

Unlike v3 (which fine-tunes fresh from V5), this initializes from V9-v2 so
both fixes compound: the length-confound fix already baked into V9-v2's
weights, plus the domain-matched cross-theorem hardening on top of it.

Usage:  PYTORCH_ENABLE_MPS_FALLBACK=1 python -m training.finetune_v9_v4
"""
import torch, json
from torch.utils.data import Dataset, DataLoader
from prooffilter.lightweight_dual_encoder import LightweightFilterTransformer, DataEncoder

MODEL_INIT = "models/massive_neural_filter_v9_v2.pth"
VOCAB_FILE = "models/universal_vocab.json"
HARD_DATA = "datasets/deepseek/hard_negatives_deepseek_v4.json"
LR = 2e-5
EPOCHS = 15

device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')


class HardNegativeDataset(Dataset):
    def __init__(self, data, encoder):
        self.data = data
        self.encoder = encoder

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        p_id, p_seg = self.encoder.encode(item["context"], item["positive"])
        n_id, n_seg = self.encoder.encode(item["context"], item["negative"])
        return p_id.squeeze(0), p_seg.squeeze(0), n_id.squeeze(0), n_seg.squeeze(0)


def fine_tune():
    with open(VOCAB_FILE) as f: vocab = json.load(f)
    with open(HARD_DATA) as f: data = json.load(f)

    encoder = DataEncoder(vocab)
    model = LightweightFilterTransformer(len(vocab)).to(device)
    model.load_state_dict(torch.load(MODEL_INIT, map_location=device, weights_only=True))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    loader = DataLoader(HardNegativeDataset(data, encoder), batch_size=1, shuffle=True)

    print(f"Training V9-v4 (init=V9-v2) on {len(data)} domain-matched hard negatives...")

    for epoch in range(EPOCHS):
        total_loss = 0
        for p_id, p_seg, n_id, n_seg in loader:
            optimizer.zero_grad()
            p_score = model(p_id.to(device), p_seg.to(device))
            n_score = model(n_id.to(device), n_seg.to(device))
            label = torch.ones(1).to(device)
            loss = torch.nn.functional.margin_ranking_loss(p_score.view(1), n_score.view(1), label, margin=0.3)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch} | Loss: {total_loss/len(loader):.4f}")

    torch.save(model.state_dict(), "models/massive_neural_filter_v9_v4.pth")
    print("Saved models/massive_neural_filter_v9_v4.pth")


if __name__ == "__main__":
    fine_tune()
