import json
import os
import time
import random
import numpy as np
from sklearn.neural_network import MLPClassifier
from train_filter import load_data, featurize
from pantograph.server import Server

# --- SETUP ---
PROJECT_NAME = "verification_benchmark"
THEOREMS_TO_TEST = [
    {"name": "and_comm_long", "stmt": "∀ P Q : Prop, P ∧ Q ↔ Q ∧ P"},
    {"name": "List.append_nil", "stmt": "∀ (α : Type) (as : List α), as ++ [] = as"}
]
COMMON_TACTICS = ["intros", "simp", "assumption", "constructor", "cases ‹_ ∧ _›", "left", "right", "rfl"]

def setup_project():
    os.makedirs(PROJECT_NAME, exist_ok=True)
    with open(f"{PROJECT_NAME}/lakefile.lean", "w") as f:
        f.write(f"import Lake\\nopen Lake DSL\\npackage {PROJECT_NAME} {{ }}\\nlean_lib Theorems {{ }}")
    with open(f"{PROJECT_NAME}/Theorems.lean", "w") as f:
        f.write("import Lean\\n")

def run_bench(use_filter=False, model=None):
    setup_project()
    server = Server(project_path=PROJECT_NAME)
    
    total_calls = 0
    start_time = time.time()
    solved = 0
    
    for thm in THEOREMS_TO_TEST:
        queue = [{"state": server.goal_start(thm["stmt"]), "path": [], "depth": 0}]
        visited = 0
        while queue and visited < 100:
            node = queue.pop(0)
            visited += 1
            
            # Predict candidates
            candidates = []
            for tac in COMMON_TACTICS:
                path = node["path"] + [tac]
                if use_filter:
                    entry = {"raw_tactics": path, "tokenized_tactics": []} # featurize will handle tokens
                    feat = np.array([featurize(entry, "all")])
                    score = model.predict_proba(feat)[0, 1]
                    if score > 0.3: # 30% retention threshold
                        candidates.append((tac, score))
                else:
                    candidates.append((tac, 1.0))
            
            # Execute top candidates
            for tac, _ in candidates[:4]: # Limit branching
                total_calls += 1
                try:
                    next_state = server.goal_tactic(node["state"], tac)
                    if not next_state.goals:
                        solved += 1
                        queue = [] # Break inner loop
                        break
                    queue.append({"state": next_state, "path": node["path"] + [tac], "depth": node["depth"] + 1})
                except:
                    continue
    
    server._close()
    return solved, total_calls, time.time() - start_time

def main():
    # 1. Train the model
    print("Training Gatekeeper...")
    data = load_data("dataset_mutation_expanded_clean.jsonl")
    X = np.array([featurize(e, "all") for e in data])
    y = np.array([e["label"] for e in data])
    model = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=1000, random_state=42)
    model.fit(X, y)
    
    # 2. Benchmark
    print("\n--- LIVE SEARCH BENCHMARK (Critique 6) ---")
    
    print("Running WITHOUT Filter...")
    solved_no, calls_no, time_no = run_bench(False)
    
    print("Running WITH Gatekeeper Filter...")
    solved_gk, calls_gk, time_gk = run_bench(True, model)
    
    print(f"\nMethod      | Solved | Lean Calls | Wall Time")
    print(f"------------|--------|------------|----------")
    print(f"No Filter   | {solved_no:<6} | {calls_no:<10} | {time_no:.2f}s")
    print(f"Gatekeeper  | {solved_gk:<6} | {calls_gk:<10} | {time_gk:.2f}s")
    
    savings = (1 - (calls_gk / calls_no)) * 100 if calls_no > 0 else 0
    print(f"\nVerification Savings: {savings:.1f}%")
    print(f"Speedup Factor: {time_no/time_gk:.2f}x")

if __name__ == "__main__":
    main()
