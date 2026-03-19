import os
import json
import joblib
import numpy as np
from openai import OpenAI
from re_eval_core import featurize, load_data
from pantograph.server import Server

# --- CONFIGURATION ---
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
PROJECT_NAME = "verification_lite"
MODEL_PATH = "gatekeeper_model_expanded.pkl"
THEOREMS_FILE = "new_thms_verified.json"

def tokenize_custom(tacs):
    VOCAB = {"intro", "intros", "simp", "assumption", "cases", "constructor", "repeat", "rfl", "rw", "specialize", "apply", "left", "right", "trivial", "induction"}
    ALIASES = {"rewrite": "rw", "intros": "intro", "repeat": "repeat"}
    tokens = []
    for t in tacs:
        t_clean = t.strip().split('--')[0].strip() 
        if not t_clean: continue
        parts = t_clean.split()
        if not parts: continue
        head = parts[0].lower().strip('(').strip(')')
        head = ALIASES.get(head, head)
        tokens.append(head if head in VOCAB or head == "intro" else "UNK")
    return tokens

def get_llm_candidates(stmt, n=5):
    prompt = f"Provide {n} diverse candidate tactic proofs for: {stmt}. Format as JSON: {{\"candidates\": [[\"intros\", \"rfl\"]]}}"
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            response_format={ "type": "json_object" }
        )
        return json.loads(response.choices[0].message.content).get("candidates", [])
    except: return []

def verify_on_lean(server, stmt, tacs):
    try:
        state = server.goal_start(stmt)
        for tac in tacs: state = server.goal_tactic(state, tac)
        return not state.goals
    except: return False

def main():
    gk = joblib.load(MODEL_PATH)
    server = Server(project_path=PROJECT_NAME)
    with open(THEOREMS_FILE) as f: verified_thms = json.load(f)

    # Use a bigger test set for "Massive" reporting
    test_set = verified_thms[:10]
    all_results = []

    print("\n--- LIVE LLM VETO BENCHMARK (MASSIVE MODEL) ---")
    for thm in test_set:
        candidates = get_llm_candidates(thm['stmt'], n=5)
        for tacs in candidates:
            tokens = tokenize_custom(tacs)
            entry = {"raw_tactics": tacs, "tokenized_tactics": tokens}
            feat = np.array([featurize(entry)])
            score = gk.predict_proba(feat)[0, 1]
            valid = verify_on_lean(server, thm['stmt'], tacs)
            all_results.append({"score": score, "valid": valid})
            print(f"Thm: {thm['name']:<20} | Score: {score:.4f} | Valid: {valid}")

    server._close()
    
    total_invalid = sum(1 for r in all_results if not r['valid'])
    vetoed = sum(1 for r in all_results if not r['valid'] and r['score'] < 0.2)
    print(f"\nSummary: {len(all_results)} candidates. Invalid: {total_invalid}. Vetoed: {vetoed}")
    if total_invalid: print(f"Veto Rate: {vetoed/total_invalid*100:.1f}%")

if __name__ == "__main__":
    main()
