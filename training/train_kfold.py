import json
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import KFold
import time
import math

# Import our components
from prooffilter.fast_symbolic_filter import fast_symbolic_filter
from prooffilter.lightweight_dual_encoder import LightweightFilterTransformer, DataEncoder

# Optimization for Apple Silicon
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print(f"Using device: {device}")

# === 1. DATA PREPARATION (Strict Separation) ===

def load_kfold_data():
    import glob
    import os
    
    # 1. Reconstruct EXACT Evaluation test set to exclude it permanently
    eval_files = ["data/mathlib_dataset_combined.json", "data/mathlib_dataset_final.json", "data/all_theorems_final.json", "data/algebra_dataset_clean.json"]
    eval_data = []
    for file in eval_files:
        try:
            data = json.load(open(file))
            if isinstance(data, list): eval_data.extend(data)
        except: pass
        
    eval_samples = []
    for d in eval_data:
        stmt = d.get('stmt', '')
        gold = d.get('gold', [])
        if stmt and gold:
            tac = gold[0] if isinstance(gold, list) else gold
            if tac: eval_samples.append((stmt, str(tac)))
            
    unique_eval = list({(s, t) for s, t in eval_samples})
    rng = random.Random(42)
    rng.shuffle(unique_eval)
    eval_set_locked = set(unique_eval[:1500])
    
    # 2. Extract Data from 65,000+ Mathlib Full Dataset!
    massive_file_path = "backend/raw/mathlib_massive_all.json"
    if not os.path.exists(massive_file_path):
        print(f"ERROR: Massive dataset not found at {massive_file_path}")
        return []
        
    print("Loading 65,000+ theorem Mathlib Dataset (292 MB). This might take a few seconds...")
    with open(massive_file_path, "r") as f:
        massive_data = json.load(f)
        
    all_samples = []
    for thm in massive_data:
        steps = thm.get("proof_steps", [])
        for step in steps:
            stmt = step.get("state_before", "")
            tac = step.get("tactic", "")
            # Only standard goals with tactics
            if stmt and tac and "⊢" in stmt:
                all_samples.append((stmt, tac.strip()))
            
    unique_all = sorted(list(set(all_samples)))
    print(f"Total Unique Valid Samples Extracted (From 65k Theorems): {len(unique_all)}")
    
    # 3. Strictly Subtract the symbolic evaluation set (zero leakage)
    train_set_valid = sorted(list(set(unique_all) - eval_set_locked))
    
    print(f"Excluded Test Set (Used for Symbolic Eval): {len(eval_set_locked)}")
    print(f"Total Remaining Samples available for Training: {len(train_set_valid)}\n")
    
    # 4. Hardware Safety Mechanism (Random Cap to prevent CPU bottleneck and OOM limits)
    MAX_SAMPLES = 10000 
    if len(train_set_valid) > MAX_SAMPLES:
        rng.shuffle(train_set_valid)
        print(f"WARNING: Capping training samples to {MAX_SAMPLES} to ensure process runs efficiently on local hardware!")
        train_set_valid = train_set_valid[:MAX_SAMPLES]
        
    return train_set_valid

def extract_context_vars(stmt):
    """Extracts actual real variables available in the Lean state context."""
    context_str = stmt.split('⊢')[0] if '⊢' in stmt else stmt
    lines = context_str.split('\n')
    vars = []
    for line in lines:
        if ':' in line:
            var_name = line.split(':')[0].strip()
            # Basic cleanup if there are multi-assignments or spaces
            var_name = var_name.split()[0] if var_name else ""
            if var_name:
                vars.append(var_name)
    return vars

def generate_adversarial_negative(stmt, gold):
    """
    Implements High-Fidelity Semantic Perturbations:
    - Tactic Substitution (apply <-> exact)
    - Direction Flip (rw [h] <-> rw [<- h])
    - Confusing Context Injection (Using real but irrelevant context vars)
    - Lemma substitution
    """
    tokens = gold.split()
    if not tokens: return "exact fake_lemma"
    
    ctx_vars = extract_context_vars(stmt)
    r = random.random()
    
    # 1. Direction Flip (Controlled Damage)
    if "rw [" in gold and r < 0.2:
        if "←" in gold: return gold.replace("← ", "")
        else: return gold.replace("[", "[← ")
            
    # 2. Lemma Substitution (Near-miss)
    elif r < 0.35:
        swaps = {
            "add_comm": "add_assoc", "add_assoc": "add_comm",
            "mul_comm": "mul_assoc", "mul_assoc": "mul_comm",
            "add_zero": "zero_add", "zero_add": "add_zero",
            "le_trans": "lt_trans", "lt_trans": "le_trans"
        }
        for k, v in swaps.items():
            if k in gold: return gold.replace(k, v)
                
    # 3. Confusing Context Injection (Adversarial Fake-out)
    elif ctx_vars and r < 0.7:
        wrong_var = random.choice(ctx_vars)
        mutated = tokens[:]
        if len(mutated) > 1:
            if mutated[1].startswith('['): mutated[1] = f"[{wrong_var}]"
            else: mutated[1] = wrong_var
            return " ".join(mutated)

    # 4. Tactic Substitution 
    if tokens[0] == "apply": return gold.replace("apply", "exact", 1)
    elif tokens[0] == "exact": return gold.replace("exact", "apply", 1)
    elif tokens[0] == "rw": return gold.replace("rw", "simp", 1)
    elif tokens[0] == "simp": return gold.replace("simp", "rw", 1)
    
    return "apply " + (random.choice(ctx_vars) if ctx_vars else "h_fake")

def generate_contrastive_dataset(valid_samples):
    """
    Contrastive Training Principle: (State, Good_Tactic, Bad_Tactic).
    We exclusively find hard negatives that PASS the symbolic filter!
    """
    dataset = [] 
    
    for stmt, gold in valid_samples:
        hard_negative = "apply h_fake_xyz"
        
        # Try up to 5 times to generate a robust negative that bypasses the symbolic bouncer
        for _ in range(5):
            candidate = generate_adversarial_negative(stmt, gold)
            passed_symbolic, _ = fast_symbolic_filter(stmt, candidate)
            
            # Very important: ensure the candidate isn't accidentally literally the gold tactic
            if passed_symbolic and candidate != gold:
                hard_negative = candidate
                break
                
        dataset.append((stmt, gold, hard_negative))
    return dataset

# === 2. VOCABULARY & TOKENIZATION ===

def build_vocab(dataset):
    print("Building vocabulary...")
    vocab = {"<PAD>": 0, "<UNK>": 1, "<CLS>": 2, "<SEP>": 3}
    idx = 4
    for stmt, gold, bad in dataset:
        words = stmt.replace('\n', ' ').split() + gold.split() + bad.split()
        for w in words:
            if w not in vocab and len(vocab) < 30000:
                vocab[w] = idx
                idx += 1
    print(f"Vocab size: {len(vocab)}")
    with open("models/lightweight_vocab.json", 'w') as f:
        json.dump(vocab, f)
    return vocab

# === 3. K-FOLD CONTRASTIVE VALIDATION ===

def train_kfold():
    train_valid_samples = load_kfold_data()
    
    if len(train_valid_samples) > 2000:
        # Lowered to 2000 for fast local execution testing
        random.seed(101)
        train_valid_samples = random.sample(train_valid_samples, 2000)
    
    # New Contrastive Pipeline Formats Data into Triples
    full_dataset = generate_contrastive_dataset(train_valid_samples)
    print(f"Total Triplet (Stmt, Gold, Hard_Bad) Size: {len(full_dataset)}")
    
    vocab = build_vocab(full_dataset)
    encoder = DataEncoder(vocab, max_seq=128)
    
    print("Encoding contrastive pairs into tensors...")
    good_inputs, good_segments = [], []
    bad_inputs, bad_segments = [], []
    
    for stmt, good_tac, bad_tac in full_dataset:
        inp_g, seg_g = encoder.encode(stmt, good_tac)
        inp_b, seg_b = encoder.encode(stmt, bad_tac)
        
        good_inputs.append(inp_g.squeeze(0))
        good_segments.append(seg_g.squeeze(0))
        bad_inputs.append(inp_b.squeeze(0))
        bad_segments.append(seg_b.squeeze(0))
        
    X_good_in = torch.stack(good_inputs)
    X_good_seg = torch.stack(good_segments)
    X_bad_in = torch.stack(bad_inputs)
    X_bad_seg = torch.stack(bad_segments)
    
    k = 5
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    
    print(f"\nStarting {k}-Fold ADVANCED CONTRASTIVE Training...")
    fold_accuracies = []
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(X_good_in)):
        print(f"\n--- FOLD {fold+1}/{k} ---")
        
        # Slicing datasets
        t_g_in, t_g_seg = X_good_in[train_idx], X_good_seg[train_idx]
        t_b_in, t_b_seg = X_bad_in[train_idx], X_bad_seg[train_idx]
        
        v_g_in, v_g_seg = X_good_in[val_idx], X_good_seg[val_idx]
        v_b_in, v_b_seg = X_bad_in[val_idx], X_bad_seg[val_idx]
        
        train_loader = DataLoader(TensorDataset(t_g_in, t_g_seg, t_b_in, t_b_seg), batch_size=32, shuffle=True)
        val_loader = DataLoader(TensorDataset(v_g_in, v_g_seg, v_b_in, v_b_seg), batch_size=64, shuffle=False)
        
        model = LightweightFilterTransformer(vocab_size=len(vocab), embed_dim=128, num_heads=4, num_layers=2).to(device)
        
        # STRATEGY 6: Margin Ranking Loss for Contrastive Training
        criterion = nn.MarginRankingLoss(margin=1.0)
        optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
        
        epochs = 4 # slightly more epochs for contrastive mapping
        for ep in range(epochs):
            model.train()
            total_loss = 0
            
            for big, bsg, bib, bsb in train_loader:
                big, bsg, bib, bsb = big.to(device), bsg.to(device), bib.to(device), bsb.to(device)
                
                optimizer.zero_grad()
                out_good = model(big, bsg)
                out_bad = model(bib, bsb)
                
                # Good should explicitly have a higher logit score than Bad by at least `margin`
                target = torch.ones(out_good.size(), device=device) 
                loss = criterion(out_good, out_bad, target)
                
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                
            model.eval()
            correct, total = 0, 0
            with torch.no_grad():
                for v_ig, v_sg, v_ib, v_sb in val_loader:
                    v_ig, v_sg, v_ib, v_sb = v_ig.to(device), v_sg.to(device), v_ib.to(device), v_sb.to(device)
                    
                    out_good = model(v_ig, v_sg)
                    out_bad = model(v_ib, v_sb)
                    
                    # Accuracy: Does the model score the true proof higher than the adversarial fake?
                    correct += (out_good > out_bad).sum().item()
                    total += out_good.size(0)
            
            val_acc = (correct / total) * 100
            print(f"  Epoch {ep+1}/{epochs} | Contrastive Loss: {total_loss/len(train_loader):.4f} | Pairwise Accuracy: {val_acc:.2f}%")
            
        fold_accuracies.append(val_acc)
        print(f"Fold {fold+1} Final Pairwise Discrimination is {val_acc:.2f}%")
        
    avg_acc = sum(fold_accuracies) / k
    print(f"\n=============================================")
    print(f"ADVANCED CONTRASTIVE VALIDATION COMPLETED")
    print(f"Average Dual-Encoder Discrimination Power: {avg_acc:.2f}%")
    print(f"=============================================")
    
    torch.save(model.state_dict(), "models/lightweight_dual_encoder_kfold_contrastive.pth")
    print("Saved weights as models/lightweight_dual_encoder_kfold_contrastive.pth")

if __name__ == "__main__":
    train_kfold()
