"""Fine-tune V9-v2 -> V9-v4 on the larger, V9-v2-scored domain-matched
DeepSeek cross-theorem hard negatives (mine_hard_negatives_v4.py).

Unlike v3 (which fine-tunes fresh from V5), this initializes from V9-v2 so
both fixes compound: the length-confound fix already baked into V9-v2's
weights, plus the domain-matched cross-theorem hardening on top of it.

Training loop (upgraded 2026-09-28, P2 from the senior expert review):
  - seeded 90/10 train/validation split (was: train on everything, blind)
  - real mini-batching (was: batch_size=1)
  - linear warmup + linear decay LR schedule (was: constant LR)
  - early stopping on validation pairwise accuracy with patience
    (was: fixed 15 epochs, always overwrote the checkpoint)
  - best-by-validation checkpoint saved to MODEL_OUT; last epoch also kept
    separately, so a bad run can never silently clobber the flagship weights

Usage:  PYTORCH_ENABLE_MPS_FALLBACK=1 python -m training.finetune_v9_v4
Env:    FINETUNE_LR / FINETUNE_EPOCHS (max) / FINETUNE_BATCH /
        FINETUNE_VAL_FRAC / FINETUNE_PATIENCE / FINETUNE_SEED
"""
import copy
import json
import os
import random

import torch
from torch.utils.data import Dataset, DataLoader

from prooffilter.device import get_device
from prooffilter.lightweight_dual_encoder import LightweightFilterTransformer, DataEncoder

MODEL_INIT = "models/massive_neural_filter_v9_v2.pth"
MODEL_OUT = "models/massive_neural_filter_v9_v4.pth"
MODEL_LAST = "models/massive_neural_filter_v9_v4_last.pth"
VOCAB_FILE = "models/universal_vocab.json"
HARD_DATA = "datasets/deepseek/hard_negatives_deepseek_v4.json"

LR = float(os.environ.get("FINETUNE_LR", "2e-5"))
EPOCHS = int(os.environ.get("FINETUNE_EPOCHS", "15"))
BATCH = int(os.environ.get("FINETUNE_BATCH", "32"))
VAL_FRAC = float(os.environ.get("FINETUNE_VAL_FRAC", "0.10"))
PATIENCE = int(os.environ.get("FINETUNE_PATIENCE", "3"))
WARMUP_FRAC = 0.10
MARGIN = 0.3
SEED = int(os.environ.get("FINETUNE_SEED", "42"))

assert 0.0 < VAL_FRAC < 1.0, f"FINETUNE_VAL_FRAC must be in (0,1), got {VAL_FRAC}"
assert EPOCHS >= 1, f"FINETUNE_EPOCHS must be >=1, got {EPOCHS}"
assert BATCH >= 1, f"FINETUNE_BATCH must be >=1, got {BATCH}"
assert PATIENCE >= 1, f"FINETUNE_PATIENCE must be >=1, got {PATIENCE}"
assert LR > 0, f"FINETUNE_LR must be >0, got {LR}"

device = get_device()


class HardNegativeDataset(Dataset):
    """Pre-encoded (context, positive, negative) triples. Encoding once up
    front avoids re-tokenizing every item on every epoch."""

    def __init__(self, data, encoder):
        self.items = []
        for item in data:
            p_id, p_seg = encoder.encode(item["context"], item["positive"])
            n_id, n_seg = encoder.encode(item["context"], item["negative"])
            self.items.append((p_id.squeeze(0), p_seg.squeeze(0),
                               n_id.squeeze(0), n_seg.squeeze(0)))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def pairwise_scores(model, loader):
    """Validation: mean margin-ranking loss and pairwise accuracy."""
    model.eval()
    tot_loss, tot_acc, n = 0.0, 0, 0
    with torch.no_grad():
        for p_id, p_seg, n_id, n_seg in loader:
            p = model(p_id.to(device), p_seg.to(device)).view(-1)
            q = model(n_id.to(device), n_seg.to(device)).view(-1)
            target = torch.ones(p.size(0), device=device)
            tot_loss += torch.nn.functional.margin_ranking_loss(
                p, q, target, margin=MARGIN).item() * p.size(0)
            tot_acc += (p > q).sum().item()
            n += p.size(0)
    return tot_loss / n, tot_acc / n


def fine_tune():
    random.seed(SEED)
    torch.manual_seed(SEED)

    with open(VOCAB_FILE) as f:
        vocab = json.load(f)
    with open(HARD_DATA) as f:
        data = json.load(f)
    assert len(data) >= 20, f"need >=20 pairs for a train/val split, got {len(data)}"

    # Seeded split: first VAL_FRAC (shuffled) held out for validation.
    idx = list(range(len(data)))
    random.Random(SEED).shuffle(idx)
    n_val = max(1, int(len(data) * VAL_FRAC))
    val_data = [data[i] for i in idx[:n_val]]
    train_data = [data[i] for i in idx[n_val:]]
    assert train_data, "validation split consumed the whole dataset; lower FINETUNE_VAL_FRAC"

    encoder = DataEncoder(vocab)
    print(f"Encoding {len(train_data)} train / {len(val_data)} val pairs...")
    train_loader = DataLoader(HardNegativeDataset(train_data, encoder),
                              batch_size=BATCH, shuffle=True)
    val_loader = DataLoader(HardNegativeDataset(val_data, encoder),
                            batch_size=BATCH)

    model = LightweightFilterTransformer(len(vocab)).to(device)
    model.load_state_dict(torch.load(MODEL_INIT, map_location=device, weights_only=True))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    # Linear warmup then linear decay to 0, per optimizer step.
    total_steps = EPOCHS * len(train_loader)
    warmup_steps = max(1, int(total_steps * WARMUP_FRAC))

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        return max(0.0, 1.0 - (step - warmup_steps) / max(1, total_steps - warmup_steps))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    print(f"Training V9-v4 (init=V9-v2): {len(train_data)} train pairs, "
          f"batch={BATCH}, lr={LR}, max_epochs={EPOCHS}, patience={PATIENCE}")

    best_acc, best_state, bad_epochs = -1.0, None, 0
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        for p_id, p_seg, n_id, n_seg in train_loader:
            optimizer.zero_grad()
            p = model(p_id.to(device), p_seg.to(device)).view(-1)
            q = model(n_id.to(device), n_seg.to(device)).view(-1)
            target = torch.ones(p.size(0), device=device)
            loss = torch.nn.functional.margin_ranking_loss(p, q, target, margin=MARGIN)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.item() * p.size(0)
        train_loss = total_loss / len(train_data)
        val_loss, val_acc = pairwise_scores(model, val_loader)
        lr_now = scheduler.get_last_lr()[0]
        print(f"Epoch {epoch:2d} | train_loss {train_loss:.4f} | "
              f"val_loss {val_loss:.4f} | val_pairwise_acc {val_acc:.4f} | lr {lr_now:.2e}")

        if val_acc > best_acc:
            best_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                print(f"Early stopping: no val improvement for {PATIENCE} epochs.")
                break

    torch.save(model.state_dict(), MODEL_LAST)
    torch.save(best_state, MODEL_OUT)
    print(f"Saved best (val_acc={best_acc:.4f}) -> {MODEL_OUT}")
    print(f"Saved last epoch        -> {MODEL_LAST}")


if __name__ == "__main__":
    fine_tune()
