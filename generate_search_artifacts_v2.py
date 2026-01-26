import json
import os
import random
from pantograph.server import Server

PROJECT_NAME = "verification_temp"
MAX_NODES = 100
MAX_DEPTH = 6
# A more realistic set of tactics that might succeed for a few steps
SUCCESS_PRONE_TACTICS = [
    "intros", "constructor", "cases ‹_ ∧ _›", "apply Eq.refl", "simp", "assumption", "rfl"
]
NOISY_TACTICS = [
    "induction n", "cases n", "left", "right", "trivial", "simp [Nat.add_comm]", "rw [Nat.add_comm]"
]
ALL_TACTICS = SUCCESS_PRONE_TACTICS + NOISY_TACTICS

def setup_project():
    os.makedirs(PROJECT_NAME, exist_ok=True)
    with open(f"{PROJECT_NAME}/lakefile.lean", "w") as f:
        f.write(f"import Lake\\nopen Lake DSL\\npackage {PROJECT_NAME} {{ }}\\nlean_lib Theorems {{ }}")
    with open(f"{PROJECT_NAME}/Theorems.lean", "w") as f:
        f.write("import Lean\\n")

def collect_search_traces(stmt, name):
    print(f"Searching: {name}")
    server = Server(project_path=PROJECT_NAME)
    queue = []
    try:
        istate = server.goal_start(stmt)
        # Always start with intros if it has foralls
        if "∀" in stmt or "→" in stmt:
            istate = server.goal_tactic(istate, "intros")
            queue.append({"state": istate, "path": ["intros"], "depth": 1})
        else:
            queue.append({"state": istate, "path": [], "depth": 0})
    except Exception:
        server._close()
        return []

    traces = []
    visited = 0
    while queue and visited < MAX_NODES:
        node = queue.pop(0)
        visited +=1
        
        # Pick 5 tactics: 3 likely ones, 2 noisy ones
        candidates = random.sample(SUCCESS_PRONE_TACTICS, 3) + random.sample(NOISY_TACTICS, 2)
        random.shuffle(candidates)

        for tac in candidates:
            if node["depth"] >= MAX_DEPTH: continue
            
            try:
                nxt = server.goal_tactic(node["state"], tac)
                new_path = node["path"] + [tac]
                closed = not nxt.goals
                
                traces.append({
                    "theorem_name": name,
                    "raw_tactics": new_path,
                    "label": 1 if closed else 0,
                    "source": "authentic_search"
                })
                
                if not closed:
                    queue.append({"state": nxt, "path": new_path, "depth": node["depth"]+1})
            except Exception:
                # Log the failure path
                traces.append({
                    "theorem_name": name,
                    "raw_tactics": node["path"] + [tac],
                    "label": 0,
                    "source": "authentic_search",
                    "reason": "tactic_fail"
                })
    server._close()
    return traces

def main():
    setup_project()
    targets = [
        {"name": "and_assoc", "stmt": "∀ P Q R : Prop, (P ∧ Q) ∧ R ↔ P ∧ (Q ∧ R)"},
        {"name": "Nat.add_assoc", "stmt": "∀ n m k : Nat, (n + m) + k = n + (m + k)"},
        {"name": "List.append_assoc", "stmt": "∀ (α : Type) (as bs cs : List α), (as ++ bs) ++ cs = as ++ (bs ++ cs)"},
        {"name": "Eq.refl", "stmt": "∀ (α : Type) (a : α), a = a"},
        {"name": "or_comm", "stmt": "∀ P Q : Prop, P ∨ Q ↔ Q ∨ P"}
    ]
    all_results = []
    for t in targets:
        all_results.extend(collect_search_traces(t["stmt"], t["name"]))
    
    with open("search_artifacts_v2.jsonl", "w") as f:
        for r in all_results:
            f.write(json.dumps(r) + "\n")
    print(f"Captured {len(all_results)} search artifacts.")

if __name__ == "__main__":
    main()
