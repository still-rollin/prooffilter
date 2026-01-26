import os
import json
import time
import numpy as np
from openai import OpenAI
from sklearn.neural_network import MLPClassifier
from train_filter import load_data, featurize
from pantograph.server import Server

# --- CONFIGURATION ---
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
PROJECT_NAME = "verification_lite"
MODELS_PATH = "dataset_mutation.jsonl"
THEOREMS_FILE = "new_thms_verified.json"

def train_gatekeeper():
    print("Training Gatekeeper...")
    data = load_data(MODELS_PATH)
    X = np.array([featurize(e, "all") for e in data])
    y = np.array([e["label"] for e in data])
    model = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=1000, random_state=42)
    model.fit(X, y)
    return model

def tokenize_custom(tacs):
    VOCAB = {"intro", "intros", "simp", "assumption", "cases", "constructor", "repeat", "rfl", "rw", "specialize", "apply", "left", "right", "trivial", "induction"}
    ALIASES = {"rewrite": "rw", "intros": "intro", "repeat": "repeat"}
    tokens = []
    for t in tacs:
        # Basic cleanup of tactic string
        t_clean = t.strip().split('--')[0].strip() # remove comments
        if not t_clean: continue
        parts = t_clean.split()
        if not parts: continue
        head = parts[0].lower().strip('(').strip(')')
        head = ALIASES.get(head, head)
        tokens.append(head if head in VOCAB or head == "intro" else "UNK")
    return tokens

def get_llm_candidates(stmt, n=5):
    print(f"Querying LLM for: {stmt}")
    prompt = f"""You are a Lean 4 formal verification assistant.
Provide {n} diverse candidate tactic proofs for the following theorem. 
Each proof should be a sequence of Lean 4 tactics.
Format your response as a JSON object with a single key 'candidates' which is a list of lists, where each inner list contains tactics as strings.
Example: {{"candidates": [["intros", "rfl"], ["intros", "simp"]]}}
Do not provide any explanation, only the JSON.

Theorem: {stmt}
Proof:"""
    
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            response_format={ "type": "json_object" }
        )
        content = response.choices[0].message.content
        # Expecting something like {"candidates": [["intro", "rfl"], ...]}
        data = json.loads(content)
        cands = data.get("candidates", [])
        print(f"  Found {len(cands)} candidates.")
        return cands
    except Exception as e:
        print(f"  LLM Error: {e}")
        return []

def verify_on_lean(server, stmt, tacs):
    try:
        state = server.goal_start(stmt)
        for tac in tacs:
            state = server.goal_tactic(state, tac)
        return not state.goals
    except:
        return False

def main():
    if not os.environ.get("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY not set.")
        return

    gk = train_gatekeeper()
    server = Server(project_path=PROJECT_NAME)
    
    with open(THEOREMS_FILE) as f:
        verified_thms = json.load(f)

    # Select representative theorems from the verified set
    selected_names = ["Nat.add_right_comm", "Nat.mul_right_comm", "Nat.mul_add", "Nat.add_mul", "Nat.add_left_cancel"]
    test_set = [t for t in verified_thms if t['name'] in selected_names]
    
    print(f"Selected {len(test_set)} theorems for benchmarking.")
    
    all_results = []
    
    print("\n--- LIVE LLM VETO BENCHMARK ---")
    print(f"{'Theorem':<20} | {'GK Score':<8} | {'Valid?':<6} | {'Tactics'}")
    print("-" * 80)

    for thm in test_set:
        candidates = get_llm_candidates(thm['stmt'], n=8)
        
        for tacs in candidates:
            # Tokenize & Featurize
            tokens = tokenize_custom(tacs)
            entry = {"raw_tactics": tacs, "tokenized_tactics": tokens}
            feat = np.array([featurize(entry, "all")])
            gk_score = gk.predict_proba(feat)[0, 1]
            
            # Verify
            is_valid = verify_on_lean(server, thm['stmt'], tacs)
            
            print(f"{thm['name']:<20} | {gk_score:<8.4f} | {str(is_valid):<6} | {tacs}")
            
            all_results.append({
                "thm": thm['name'],
                "tacs": tacs,
                "gk_score": gk_score,
                "is_valid": is_valid
            })

    server._close()

    # Analysis
    # A Veto is when GK score is low but LLM proposed it (which implies LLM thought it might work)
    # Since we don't have LLM "confidence" probability for all candidates easily, we look at the distribution.
    
    total_invalid = sum(1 for r in all_results if not r['is_valid'])
    vetoed_at_threshold = sum(1 for r in all_results if not r['is_valid'] and r['gk_score'] < 0.2)
    
    print("\n--- PERFORMANCE SUMMARY ---")
    print(f"Total LLM Candidates Tested: {len(all_results)}")
    print(f"Total Invalid Candidates: {total_invalid}")
    print(f"Successfully Vetoed (Score < 0.2): {vetoed_at_threshold}")
    if total_invalid > 0:
        print(f"Hallucination Filtering Rate: {vetoed_at_threshold/total_invalid*100:.1f}%")
    
    valid_found = sum(1 for r in all_results if r['is_valid'])
    valid_preserved = sum(1 for r in all_results if r['is_valid'] and r['gk_score'] >= 0.2)
    if valid_found > 0:
        print(f"Valid Proof Preservation: {valid_preserved/valid_found*100:.1f}%")

if __name__ == "__main__":
    main()
