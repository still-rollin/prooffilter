import json
import os
import random
import concurrent.futures
from tqdm import tqdm
from pantograph.server import Server
from generate_data import THEOREMS, VOCAB # Reusing the theorem list

PROJECT_NAME = "verification_realistic"
MAX_NODES_PER_THM = 100
MAX_DEPTH = 8
NUM_WORKERS = 4

# Diverse tactics to ensure we see many failure modes
COMMON_TACTICS = [
    "intros", "intro", "simp", "assumption", "cases", "constructor", 
    "rfl", "rw", "specialize", "apply", "left", "right", "trivial", "induction",
    "simp [Nat.add_comm]", "simp [Nat.add_assoc]", "cases ‹_ ∧ _›", "cases ‹_ ∨ _›"
]

def setup_project():
    os.makedirs(PROJECT_NAME, exist_ok=True)
    with open(f"{PROJECT_NAME}/lakefile.lean", "w") as f:
        f.write(f"import Lake\\nopen Lake DSL\\npackage {PROJECT_NAME} {{ }}\\nlean_lib Theorems {{ }}")
    with open(f"{PROJECT_NAME}/Theorems.lean", "w") as f:
        f.write("import Lean\\n")

def collect_traces(thm):
    server = Server(project_path=PROJECT_NAME)
    queue = [{"state": server.goal_start(thm["stmt"]), "path": [], "depth": 0}]
    traces = []
    visited_count = 0
    
    while queue and visited_count < MAX_NODES_PER_THM:
        node = queue.pop(random.randrange(len(queue))) # Random BFS/DFS mix
        visited_count += 1
        
        # Try a subset of tactics
        for tac in random.sample(COMMON_TACTICS, 5):
            if node["depth"] >= MAX_DEPTH: continue
            
            try:
                next_state = server.goal_tactic(node["state"], tac)
                new_path = node["path"] + [tac]
                is_closed = not next_state.goals
                
                traces.append({
                    "theorem_name": thm["name"],
                    "theorem_statement": thm["stmt"],
                    "raw_tactics": new_path,
                    "label": 1 if is_closed else 0,
                    "source": "realistic_search",
                    "depth": len(new_path)
                })
                
                if not is_closed:
                    queue.append({"state": next_state, "path": new_path, "depth": node["depth"] + 1})
            except Exception:
                # Log the failure - realistic negative sample
                traces.append({
                    "theorem_name": thm["name"],
                    "theorem_statement": thm["stmt"],
                    "raw_tactics": node["path"] + [tac],
                    "label": 0,
                    "source": "realistic_search",
                    "reason": "tactic_fail"
                })
    server._close()
    return traces

def main():
    setup_project()
    print(f"Generating realistic search artifacts for {len(THEOREMS)} theorems...")
    
    all_traces = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
        futures = {executor.submit(collect_traces, thm): thm["name"] for thm in THEOREMS}
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(THEOREMS)):
            all_traces.extend(future.result())
            
    with open("search_artifacts_realistic.jsonl", "w") as f:
        for t in all_traces:
            f.write(json.dumps(t) + "\n")
            
    print(f"Done! Saved {len(all_traces)} realistic traces to search_artifacts_realistic.jsonl")

if __name__ == "__main__":
    main()
