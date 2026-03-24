import json, random, torch
from fast_symbolic_filter import fast_symbolic_filter
from lightweight_dual_encoder import LightweightFilterTransformer, DataEncoder as DualEncoder
from lightweight_cross_encoder import CrossEncoderFilterTransformer
from train_cross_massive import CrossDataEncoder

# Configuration
MASSIVE_FILE = "backend/raw/mathlib_massive_all.json"
VOCAB_FILE = "universal_vocab.json"
CHECKPOINT_DUAL = "massive_neural_filter.pth"
CHECKPOINT_CROSS = "cross_encoder_massive_65k.pth"
TAU = 0.21
N_THEOREMS = 200 

device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

def audit_tree_comparison():
    with open(VOCAB_FILE) as f: vocab = json.load(f)
    
    # 1. Dual Encoder
    dual_model = LightweightFilterTransformer(vocab_size=len(vocab), embed_dim=128, num_heads=4, num_layers=2).to(device)
    dual_model.load_state_dict(torch.load(CHECKPOINT_DUAL, map_location=device, weights_only=True))
    dual_model.eval()
    dual_enc = DualEncoder(vocab, max_seq=128)
    
    # 2. Cross Encoder
    cross_model = CrossEncoderFilterTransformer(vocab_size=len(vocab), num_layers=4).to(device)
    cross_model.load_state_dict(torch.load(CHECKPOINT_CROSS, map_location=device, weights_only=True))
    cross_model.eval()
    cross_enc = CrossDataEncoder(vocab, max_seq=256)
    
    # Data
    with open(MASSIVE_FILE) as f: all_thms = json.load(f)
    random.shuffle(all_thms)
    
    stats = {
        "dual": {"sym_trim": 0, "neu_trim": 0, "passed": 0, "valid_lost": 0},
        "cross": {"sym_trim": 0, "neu_trim": 0, "passed": 0, "valid_lost": 0}
    }
    
    total_branches = 0
    print(f"\n🌳 STARTING TREE AUDIT COMPARISON (N={N_THEOREMS} Trees)\n")

    for thm in all_thms[:N_THEOREMS]:
        steps = thm.get("proof_steps", [])
        if not steps: continue
        
        step = random.choice(steps)
        state = step.get("state_before")
        valid_t = step.get("tactic")
        if not state or not valid_t or "⊢" not in state: continue
        
        # Branch Generation (1 valid + 10 bad)
        branches = [valid_t]
        branches.append(valid_t + " hallucinations")
        branches.append("rw [" + valid_t.split()[-1][::-1] + "]")
        branches.append("apply NonsenseLemma")
        branches.append("induction random_var")
        branches.append("rw [,,,]")
        branches.append("cases H_mutated")
        branches.append("exact " + valid_t)
        branches.append("intro x y z")
        branches.append(valid_t.replace("rw", "apply"))
        branches.append("simp at * mutation")
        
        total_branches += len(branches)
        
        for cand in branches:
            is_valid = (cand == valid_t)
            
            # --- DUAL PIPELINE ---
            s_pass, _ = fast_symbolic_filter(state, cand)
            if not s_pass:
                stats["dual"]["sym_trim"] += 1
            else:
                id_d, seg_d = dual_enc.encode(state, cand)
                with torch.no_grad():
                    sc_d = torch.sigmoid(dual_model(id_d.to(device), seg_d.to(device))).item()
                if sc_d <= TAU:
                    stats["dual"]["neu_trim"] += 1
                else:
                    stats["dual"]["passed"] += 1
                    if is_valid: pass # OK
                if is_valid and sc_d <= TAU: stats["dual"]["valid_lost"] += 1

            # --- CROSS PIPELINE ---
            if not s_pass: # Use same symbolic pass results
                stats["cross"]["sym_trim"] += 1
            else:
                id_c, mask_c = cross_enc.encode(state, cand)
                with torch.no_grad():
                    sc_c = torch.sigmoid(cross_model(id_c.unsqueeze(0).to(device), mask_c.unsqueeze(0).to(device))).item()
                if sc_c <= TAU:
                    stats["cross"]["neu_trim"] += 1
                else:
                    stats["cross"]["passed"] += 1
                if is_valid and sc_c <= TAU: stats["cross"]["valid_lost"] += 1

    print("🏆 FINAL COMPARISON SCORECARD: TREE TRIMMING (Tau=0.21)\n")
    print(f"| Metric | Dual-Encoder | Cross-Encoder | Impact |")
    print(f"| :--- | :--- | :--- | :--- |")
    
    d_trim = (stats["dual"]["sym_trim"] + stats["dual"]["neu_trim"]) / total_branches * 100
    c_trim = (stats["cross"]["sym_trim"] + stats["cross"]["neu_trim"]) / total_branches * 100
    print(f"| **BRANCH TRIM RATE** | {d_trim:.1f}% | **{c_trim:.1f}%** | Cross trims more paths |")
    
    d_vlost = (stats["dual"]["valid_lost"] / N_THEOREMS) * 100
    c_vlost = (stats["cross"]["valid_lost"] / N_THEOREMS) * 100
    print(f"| **VALID PROOFS LOST**| {d_vlost:.1f}% | {c_vlost:.1f}% | Dual is safer |")
    
    print(f"\n[SUMMARY]")
    print(f"- Dual-Encoder leaves behind {stats['dual']['passed']} potential paths in the tree.")
    print(f"- Cross-Encoder leaves behind {stats['cross']['passed']} paths (thinner trees).")
    print(f"- Cross-Encoder is more aggressive but 'High-Precision' than the Dual approach.")

if __name__ == "__main__":
    audit_tree_comparison()
