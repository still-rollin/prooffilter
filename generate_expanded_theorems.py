import os
import json
import time
from openai import OpenAI
from pantograph.server import Server

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
PROJECT_NAME = "verification_lite"

def setup_project():
    os.makedirs(PROJECT_NAME, exist_ok=True)
    if not os.path.exists(f"{PROJECT_NAME}/lakefile.lean"):
        with open(f"{PROJECT_NAME}/lakefile.lean", "w") as f:
            f.write(f"import Lake\nopen Lake DSL\npackage {PROJECT_NAME} {{ }}\nlean_lib Theorems {{ }}")
    if not os.path.exists(f"{PROJECT_NAME}/Theorems.lean"):
        with open(f"{PROJECT_NAME}/Theorems.lean", "w") as f:
            f.write("import Lean\n")

def generate_theorems(batch_size=100):
    prompt = f"""You are a Lean 4 formal verification expert. 
Generate {batch_size} CHALLENGING Lean 4 theorems requiring exactly 5-10 tactics.
Follow these rules STRICTLY:
1. Focus on structural Propositional Logic (distributivity, De Morgan's, nested cases) and List properties.
2. Use ONLY basic tactics: intro, intros, cases, constructor, assumption, apply, rfl, simp, rw, left, right, repeat.
3. Every theorem MUST be self-contained (no unknown α, no external lemmas unless imported).
4. Do NOT use `induction` for this batch; focus on multi-case Propositional logic and List transformations that can be solved by cases or simp.
5. Example format:
{{"name": "and_or_distrib_2", "stmt": "∀ (P Q R : Prop), P ∧ (Q ∨ R) ↔ (P ∧ Q) ∨ (P ∧ R)", "gold": ["intros", "constructor", "intro h", "cases h", "cases ‹Q ∨ R›", "left", "constructor", "assumption", "assumption", "right", "constructor", "assumption", "assumption", "intro h", "cases h", "cases ‹P ∧ Q›", "constructor", "assumption", "left", "assumption", "cases ‹P ∧ R›", "constructor", "assumption", "right", "assumption"]}} (This is long and structural!)

Format your response as a JSON object with a single key 'theorems' which is a list of objects.
"""
    
    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            response_format={ "type": "json_object" }
        )
        data = json.loads(response.choices[0].message.content)
        return data.get("theorems", [])
    except Exception as e:
        print(f"Error generating theorems: {e}")
        return []

def verify_theorems(theorems):
    server = Server(project_path=PROJECT_NAME)
    verified = []
    for thm in theorems:
        name = thm.get("name")
        stmt = thm.get("stmt")
        gold = thm.get("gold")
        if not name or not stmt or not gold: continue
        
        print(f"Verifying {name}...")
        try:
            state = server.goal_start(stmt)
            for tac in gold:
                state = server.goal_tactic(state, tac)
            if not state.goals:
                verified.append(thm)
                print(f"  OK")
            else:
                print(f"  FAIL (goals left)")
        except Exception as e:
            print(f"  ERROR: {e}")
    server._close()
    return verified

def main():
    setup_project()
    all_verified = []
    
    # We want a focused batch of complex theorems
    for i in range(3): # 3 batches of 100
        print(f"\n--- Batch {i+1}/3 ---")
        thms = generate_theorems(100)
        verified = verify_theorems(thms)
        all_verified.extend(verified)
        print(f"Found {len(verified)} verified LONG theorems in batch {i+1}.")
        
        with open("long_theorems_raw.json", "w") as f:
            json.dump(all_verified, f, indent=2)
            
    print(f"\nTotal verified LONG theorems: {len(all_verified)}")

if __name__ == "__main__":
    main()
