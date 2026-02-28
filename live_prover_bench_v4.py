import os
import json
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
import time
import random
from pantograph import Server
from symbolic_filter_poc import symbolic_filter

# --- AUTH ---
os.environ["GITHUB_ACCESS_TOKEN"] = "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"

# --- CONFIG ---
VOCAB_FILE = "vocab_transformer_massive.json"
MODEL_FILE = "model_transformer_massive.pth"
MAX_SEQ_LEN = 512

# --- MODEL DEFINITION ---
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

def encode(state, tactic, vocab):
    s_tokens = [vocab.get(t, 1) for t in state.replace('\n', ' ').split()][:256]
    t_tokens = [vocab.get(t, 1) for t in tactic.replace(';', ' ').split()][:64]
    return ([3] + s_tokens + [2] + t_tokens + [2])[:MAX_SEQ_LEN]

# --- PROVER LOGIC ---
class LiveProver:
    def __init__(self, vocab, model, device):
        self.vocab = vocab
        self.model = model
        self.device = device
        self.hard_negatives = [
            "ring", "linarith", "aesop", "simp", "norm_num", 
            "rw [add_comm]", "rw [mul_comm]", "cases P", "induction Q",
            "exact True.intro", "apply Eq.refl", "constructor", "intro h",
            "split", "left", "right", "trivial", "contradiction"
        ]

    def filter_candidates(self, state, candidates, top_k=5):
        # 1. Symbolic Phase
        passed_symbolic = []
        for c in candidates:
            # DEBUG: Catching what symbolic_filter thinks
            keep, reason = symbolic_filter(state, c)
            if keep: 
                passed_symbolic.append(c)
            else: 
                print(f"      [Symbolic Drop] {c}: {reason}")

        # 2. Neural Phase
        X_list = [torch.tensor(encode(state, c, self.vocab), dtype=torch.long) for c in passed_symbolic]
        X = pad_sequence(X_list, batch_first=True, padding_value=0).to(self.device)
        
        with torch.no_grad():
            logits = self.model(X).squeeze()
            if logits.dim() == 0: logits = logits.unsqueeze(0)
            scores = torch.sigmoid(logits).cpu().numpy()
        
        ranked = sorted(zip(passed_symbolic, scores), key=lambda x: x[1], reverse=True)
        return [x[0] for x in ranked[:top_k]]

    def run_proof_attempt(self, server, name, goal_expr, golden_steps, use_filter=True):
        print(f"\n--- Theorem: {name} (Filter: {use_filter}) ---")
        try:
            current_state = server.goal_start(goal_expr)
            print(f"   Initial state_str: {repr(str(current_state))}")
        except Exception as e:
            print(f"Failed to start goal: {e}")
            return 0, 0

        lean_calls = 0
        steps_proved = 0
        
        for golden_tac in golden_steps:
            state_str = str(current_state)
            
            # Create a pool of 50 candidates
            candidates = [golden_tac] + [random.choice(self.hard_negatives) for _ in range(49)]
            random.shuffle(candidates)
            
            if use_filter:
                to_try = self.filter_candidates(state_str, candidates, top_k=5)
                print(f"   Step {steps_proved+1} top-5: {to_try}")
            else:
                to_try = candidates
            
            # Execute in Lean
            found = False
            for tac in to_try:
                lean_calls += 1
                try:
                    next_state = server.goal_tactic(current_state, tac)
                    current_state = next_state
                    steps_proved += 1
                    found = True
                    # print(f"   Step {steps_proved}: success with '{tac}'")
                    break
                except Exception:
                    continue
            
            if not found:
                print(f"  [FAIL] Could not progress at step {steps_proved+1}")
                if use_filter:
                    # Check if golden tactic was even in the list
                    if golden_tac not in to_try:
                         print(f"  [DEBUG] Golden tactic '{golden_tac}' was PRUNED BY FILTER")
                break
                
        print(f"  RESULT: {steps_proved}/{len(golden_steps)} steps. Total Lean Calls: {lean_calls}")
        return steps_proved, lean_calls

# --- MAIN ---
def main():
    print("Loading ProofFilter and starting Pantograph...")
    with open(VOCAB_FILE, 'r') as f:
        vocab = json.load(f)
    
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = FilterTransformer(len(vocab), 256, 8, 4).to(device)
    model.load_state_dict(torch.load(MODEL_FILE, map_location=device))
    model.eval()

    prover = LiveProver(vocab, model, device)
    server = Server(project_path=".")

    test_cases = [
        {
            "name": "and_comm",
            "goal": "∀ P Q : Prop, P ∧ Q ↔ Q ∧ P",
            "steps": ["intros", "constructor", "intro h", "cases h", "constructor", "assumption", "assumption", "intro h", "cases h", "constructor", "assumption", "assumption"]
        },
        {
            "name": "Nat.zero_add",
            "goal": "∀ n : Nat, 0 + n = n",
            "steps": ["simp"]
        }
    ]

    results_summary = []
    for case in test_cases:
        # 1. Baseline
        _, calls_base = prover.run_proof_attempt(server, case['name'], case['goal'], case['steps'], use_filter=False)
        
        # 2. Filtered
        _, calls_filter = prover.run_proof_attempt(server, case['name'], case['goal'], case['steps'], use_filter=True)
        
        results_summary.append((case['name'], calls_base, calls_filter))

    print("\n" + "="*50)
    print(" LIVE REPRODUCIBILITY REPORT")
    print("="*50)
    for name, base, filt in results_summary:
        print(f"Theorem: {name}")
        print(f"  Baseline Lean Calls: {base}")
        print(f"  Filtered Lean Calls: {filt}")
        if filt > 0:
            print(f"  Efficiency Boost: {base/filt:.1f}x")
    print("="*50)

if __name__ == "__main__":
    main()
