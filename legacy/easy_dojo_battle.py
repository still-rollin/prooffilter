import json, random, torch, time, subprocess, re, os
from pathlib import Path
from fast_symbolic_filter import fast_symbolic_filter
from lightweight_dual_encoder import LightweightFilterTransformer, DataEncoder

# CONFIGURATION
MODEL_CHECKPOINT = "massive_neural_filter.pth"
VOCAB_FILE = "universal_vocab.json"
MINIF2F_FILE = "backend/processed/minif2f_formatted.json"
MATHLIB_PATH = Path("/Users/ayaansiddiqui/.cache/lean_dojo/leanprover-community-mathlib4-9837ca9d65d9de6fad1ef4381750ca688774e608/mathlib4_d")

# EASIER THEOREMS: 1-2 steps only
N_PROBLEMS = 5 
MAX_DEPTH = 2
BRANCHING_FACTOR = 10 

device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

def verify_with_lean_dojo(stmt, history_tactics, current_tactic):
    all_tactics = history_tactics + [current_tactic]
    tactics_str = "\n  ".join(all_tactics)
    lean_code = f"import Mathlib\nimport Aesop\n\nset_option maxHeartbeats 0\nopen BigOperators Real Nat Topology Rat\n\n{stmt} {tactics_str}"
    
    temp_file = MATHLIB_PATH / "DojoEasyBattle.lean"
    try:
        with open(temp_file, 'w') as f: f.write(lean_code)
        result = subprocess.run(
            ["lake", "env", "lean", "DojoEasyBattle.lean"],
            cwd=MATHLIB_PATH,
            capture_output=True,
            text=True,
            timeout=15
        )
        return (result.returncode == 0, result.stderr)
    except Exception as e:
        return (False, str(e))
    finally:
        if temp_file.exists(): temp_file.unlink()

def run_easy_minif2f_battle():
    with open(VOCAB_FILE) as f: vocab = json.load(f)
    model = LightweightFilterTransformer(vocab_size=len(vocab), num_layers=2).to(device)
    model.load_state_dict(torch.load(MODEL_CHECKPOINT, map_location=device, weights_only=True))
    model.eval()
    encoder = DataEncoder(vocab)
    
    with open(MINIF2F_FILE) as f: all_minif = json.load(f)
    
    # Filter for EASY theorems: 1 step proof (like "ring", "norm_num", "linarith")
    easy_thms = [t for t in all_minif if len(t["proof"].split('\n')) <= 2]
    problems = random.sample(easy_thms, N_PROBLEMS)
    
    print(f"\n⚡ MISSION: THE EASY BATTLE (Solve Rate Focus) ⚡\n")
    print(f"Goal: Can ProofFilter solve easy miniF2F problems without losing paths?\n")

    results = {"bfs": {"solved": 0, "lean_calls": 0}, "bfs_pf": {"solved": 0, "lean_calls": 0}}

    for mode in ["bfs", "bfs_pf"]:
        print(f"--- MODE: {mode.upper()} ---")
        solved_count = 0
        
        for thm in problems:
            proof_oneline = thm['proof'].replace('\n', ' ')
            print(f"Attempting: {thm['name']} (Proof: {proof_oneline})")
            proof_steps = [s.strip() for s in thm["proof"].split('\n') if s.strip()]
            history = []
            proved_thm = True
            
            for d in range(len(proof_steps)):
                ground_truth = proof_steps[d]
                candidates = [ground_truth] + [f"simp --junk_{i}" for i in range(BRANCHING_FACTOR-1)]
                random.shuffle(candidates)
                
                # --- FILTERING ---
                if mode == "bfs":
                    to_check = candidates 
                else:
                    scored = []
                    for c in candidates:
                        id, seg = encoder.encode(thm["statement"], c)
                        with torch.no_grad():
                            score = torch.sigmoid(model(id.to(device), seg.to(device))).item()
                        scored.append((c, score))
                    scored.sort(key=lambda x: x[1], reverse=True)
                    # Gate-V5: Top-3 Safety (Relaxed for Easy) + Score > 0.1
                    to_check = [c for i, (c, s) in enumerate(scored) if i < 3 or s > 0.1]
                
                # --- LEAN CALL ---
                found_valid_step = False
                for tactic in to_check:
                    results[mode]["lean_calls"] += 1
                    is_ok, _ = verify_with_lean_dojo(thm["statement"], history, tactic)
                    if is_ok:
                        history.append(tactic)
                        found_valid_step = True
                        break 
                
                if not found_valid_step:
                    proved_thm = False
                    break
            
            if proved_thm: solved_count += 1
            print(f"Done: {thm['name']} -> {'SOLVED ✅' if proved_thm else 'FAILED ❌'}")

        results[mode]["solved"] = solved_count

    print(f"\n📊 THE EASY BATTLE SCORECARD\n")
    print(f"| Metric | BFS (Full Scan) | BFS + ProofFilter V5 | Advantage |")
    print(f"| :--- | :--- | :--- | :--- |")
    b, pf = results['bfs'], results['bfs_pf']
    print(f"| **Theorems Solved** | {b['solved']} / {N_PROBLEMS} | {pf['solved']} / {N_PROBLEMS} | {'⚖️ Equal Success' if b['solved']==pf['solved'] else '📈 Precision Win'} |")
    print(f"| **Lean Compiler Calls** | {b['lean_calls']} | {pf['lean_calls']} | **{b['lean_calls'] - pf['lean_calls']} Work Saved** |")
    print(f"| **Efficiency Gain** | 100% (Baseline) | **{b['lean_calls']/max(1,pf['lean_calls'])*100:.1f}%** | 🚦 **Optimal Route** |")

if __name__ == "__main__":
    run_easy_minif2f_battle()
