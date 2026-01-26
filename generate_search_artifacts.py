import json
import os
import random
from tqdm import tqdm
from pantograph.server import Server

PROJECT_NAME = "verification_temp"
MAX_NODES = 50 
MAX_DEPTH = 5
COMMON_TACTICS = [
    "intros", "simp", "rfl", "assumption", "trivial", "constructor",
    "cases ‹_ ∧ _›", "cases ‹_ ∨ _›", "left", "right", "cases n", "induction n", "simp [Nat.add_comm]"
]

def setup_project():
    os.makedirs(PROJECT_NAME, exist_ok=True)
    with open(f"{PROJECT_NAME}/lakefile.lean", "w") as f:
        f.write(f"import Lake\\nopen Lake DSL\\npackage {PROJECT_NAME} {{ }}\\nlean_lib Theorems {{ }}")
    with open(f"{PROJECT_NAME}/Theorems.lean", "w") as f:
        f.write("import Lean\\n")

def collect_search_traces(stmt, name):
    print(f"\nSearching for: {name}")
    server = Server(project_path=PROJECT_NAME)
    
    queue = []
    try:
        initial_state = server.goal_start(stmt)
        queue.append({"state": initial_state, "path": [], "depth": 0})
    except Exception as e:
        print(f"Failed to start goal: {e}")
        return []

    visited_count = 0
    traces = []
    
    while queue and visited_count < MAX_NODES:
        node = queue.pop(0)
        visited_count += 1
        
        # Try several tactics from this state
        sampled_tactics = random.sample(COMMON_TACTICS, 4)
        
        for tac in sampled_tactics:
            if node["depth"] >= MAX_DEPTH:
                continue
                
            try:
                next_state = server.goal_tactic(node["state"], tac)
                new_path = node["path"] + [tac]
                is_goal_closed = not next_state.goals
                
                # Record this "search path"
                traces.append({
                    "theorem_name": name,
                    "theorem_statement": stmt,
                    "raw_tactics": new_path,
                    "label": 1 if is_goal_closed else 0,
                    "depth": len(new_path),
                    "source": "stochastic_search"
                })
                
                if is_goal_closed:
                    print(f"  [FOUND PROOF] Path: {new_path}")
                else:
                    queue.append({
                        "state": next_state,
                        "path": new_path,
                        "depth": node["depth"] + 1
                    })
            except Exception:
                # Tactic failed - this is exactly what we want to log!
                traces.append({
                    "theorem_name": name,
                    "theorem_statement": stmt,
                    "raw_tactics": node["path"] + [tac],
                    "label": 0,
                    "reason": "tactic_fail",
                    "source": "stochastic_search"
                })

    server._close()
    return traces

def main():
    setup_project()
    targets = [
        {"name": "and_comm", "stmt": "∀ P Q : Prop, P ∧ Q ↔ Q ∧ P"},
        {"name": "Nat.add_comm", "stmt": "∀ n m : Nat, n + m = m + n"},
        {"name": "List.append_nil", "stmt": "∀ (α : Type) (as : List α), as ++ [] = as"}
    ]
    
    all_traces = []
    for t in targets:
        all_traces.extend(collect_search_traces(t["stmt"], t["name"]))
    
    output_file = "search_artifacts.jsonl"
    with open(output_file, "w") as f:
        for t in all_traces:
            f.write(json.dumps(t) + "\n")
            
    print(f"\nDone! Captured {len(all_traces)} authentic search traces to {output_file}")

if __name__ == "__main__":
    main()
