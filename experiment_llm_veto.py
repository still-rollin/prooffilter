import json
import os
import numpy as np
from sklearn.neural_network import MLPClassifier
from train_filter import load_data, featurize
from pantograph.server import Server

# --- CONFIGURATION ---
PROJECT_NAME = "verification_lite"
MODELS_PATH = "dataset_mutation.jsonl"

# --- THEOREMS & LLM HALLUCINATIONS (Simulated LLM Output) ---
# Each entry is (Theorem Name, Statement, List of LLM Candidate Proofs)
# Each candidate is (Tac List, Predicted by LLM as "High Confidence"?)
LLM_OUTPUTS = [
    {
        "name": "Nat.add_assoc",
        "stmt": "∀ n m k : Nat, (n + m) + k = n + (m + k)",
        "candidates": [
            {"tacs": ["intros", "simp"], "llm_conf": 0.95, "desc": "Confident but insufficient (needs induction)"},
            {"tacs": ["intros", "induction n", "simp", "simp"], "llm_conf": 0.90, "desc": "Correct proof"},
            {"tacs": ["intros", "rfl"], "llm_conf": 0.85, "desc": "Hallucinated rfl (not true by rfl)"}
        ]
    },
    {
        "name": "and_comm",
        "stmt": "∀ P Q : Prop, P ∧ Q ↔ Q ∧ P",
        "candidates": [
            {"tacs": ["intros", "constructor", "assumption"], "llm_conf": 0.92, "desc": "Hallucinated skip (needs cases)"},
            {"tacs": ["intros", "constructor", "intro h", "cases h", "assumption", "assumption", "intro h", "cases h", "assumption", "assumption"], "llm_conf": 0.88, "desc": "Correct verbose proof"},
            {"tacs": ["intros", "simp"], "llm_conf": 0.98, "desc": "Simplification (may fail on core lean 4)"}
        ]
    },
    {
        "name": "List.reverse_reverse",
        "stmt": "∀ (α : Type) (as : List α), as.reverse.reverse = as",
        "candidates": [
            {"tacs": ["intros", "simp"], "llm_conf": 0.99, "desc": "Aggressive simplication (insufficient)"},
            {"tacs": ["intros", "induction as", "simp", "simp"], "llm_conf": 0.85, "desc": "Correct induction (if simp knows reverse)"}
        ]
    }
]

def train_gatekeeper():
    print("Training Gatekeeper...")
    data = load_data(MODELS_PATH)
    X = np.array([featurize(e, "all") for e in data])
    y = np.array([e["label"] for e in data])
    model = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=1000, random_state=42)
    model.fit(X, y)
    return model

def verify_candidate(server, stmt, tacs):
    try:
        state = server.goal_start(stmt)
        for tac in tacs:
            state = server.goal_tactic(state, tac)
        return not state.goals
    except:
        return False

def tokenize_custom(tacs):
    VOCAB = {"intro", "intros", "simp", "assumption", "cases", "constructor", "repeat", "rfl", "rw", "specialize", "apply", "left", "right", "trivial", "induction"}
    ALIASES = {"rewrite": "rw", "intros": "intro", "repeat": "repeat"}
    tokens = []
    for t in tacs:
        head = t.strip().strip('()').split()[0].lower()
        head = ALIASES.get(head, head)
        tokens.append(head if head in VOCAB or head == "intro" else "UNK")
    return tokens

def main():
    gk = train_gatekeeper()
    server = Server(project_path=PROJECT_NAME)
    
    results = []
    print("\n--- LLM VETO EXPERIMENT: SYNERGY ANALYSIS ---")
    print(f"{'Theorem':<15} | {'Description':<30} | {'LLM Conf':<8} | {'GK Score':<8} | {'Lean Valid?'}")
    print("-" * 85)

    for item in LLM_OUTPUTS:
        for cand in item["candidates"]:
            # Setup entry for featurize
            entry = {
                "raw_tactics": cand["tacs"],
                "tokenized_tactics": tokenize_custom(cand["tacs"])
            }
            # GK Prediction
            feat = np.array([featurize(entry, "all")])
            gk_score = gk.predict_proba(feat)[0, 1]
            
            # Lean Ground Truth
            is_valid = verify_candidate(server, item["stmt"], cand["tacs"])
            
            # Record
            status = "VETOED" if gk_score < 0.2 and cand["llm_conf"] > 0.8 else "PASS"
            if is_valid: status = "O.K."
            
            results.append({
                "thm": item["name"],
                "gk": gk_score,
                "llm": cand["llm_conf"],
                "valid": is_valid,
                "status": status
            })
            
            print(f"{item['name']:<15} | {cand['desc']:<30} | {cand['llm_conf']:<8.2f} | {gk_score:<8.4f} | {is_valid}")

    server._close()
    
    # Summary of Synergy
    vetoed_wrong = sum(1 for r in results if r["status"] == "VETOED" and not r["valid"])
    missed_wrong = sum(1 for r in results if not r["valid"] and r["status"] != "VETOED")
    
    print("\n--- SYNERGY SUMMARY ---")
    print(f"Total Confident Hallucinations: {sum(1 for r in results if not r['valid'])}")
    print(f"Gatekeeper Vetoed (Correctly): {vetoed_wrong}")
    print(f"Gatekeeper Missing: {missed_wrong}")
    if (vetoed_wrong + missed_wrong) > 0:
        print(f"Hallucination Reduction Rate: {vetoed_wrong/(vetoed_wrong+missed_wrong)*100:.1f}%")

if __name__ == "__main__":
    main()
