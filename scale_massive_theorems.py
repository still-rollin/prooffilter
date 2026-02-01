import os
import json
import time
from openai import OpenAI
from pantograph.server import Server

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
PROJECT_NAME = "verification_massive"

def setup_project():
    os.makedirs(PROJECT_NAME, exist_ok=True)
    if not os.path.exists(f"{PROJECT_NAME}/lakefile.lean"):
        with open(f"{PROJECT_NAME}/lakefile.lean", "w") as f:
            f.write(f"import Lake\nopen Lake DSL\npackage {PROJECT_NAME} {{ }}\nlean_lib Theorems {{ }}")
    if not os.path.exists(f"{PROJECT_NAME}/Theorems.lean"):
        with open(f"{PROJECT_NAME}/Theorems.lean", "w") as f:
            f.write("import Lean\n")

def generate_theorems_batch(batch_id, count=50):
    prompt = f"""You are a Lean 4 formal verification expert. 
Generate {count} unique Lean 4 theorems focusing on:
- Set theory (subset, union, intersection)
- Functional properties (composition, injectivity)
- Advanced arithmetic (modular, inequalities)
- Induction on custom types (Trees, Options)

Rules:
1. Use ONLY basic tactics: intro, intros, cases, constructor, assumption, apply, rfl, simp, rw, left, right, repeat, induction.
2. Every theorem MUST be self-contained.
3. Batch ID: {batch_id} (Ensure uniqueness).
Format: JSON object with a single key 'theorems' containing list of {{name, stmt, gold}}.
"""
    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            response_format={ "type": "json_object" }
        )
        return json.loads(response.choices[0].message.content).get("theorems", [])
    except Exception as e:
        print(f"Error: {e}")
        return []

def verify_and_save(theorems, existing_file="massive_theorems.jsonl"):
    server = Server(project_path=PROJECT_NAME)
    count = 0
    with open(existing_file, "a") as f:
        for thm in theorems:
            try:
                state = server.goal_start(thm["stmt"])
                for tac in thm["gold"]:
                    state = server.goal_tactic(state, tac)
                if not state.goals:
                    f.write(json.dumps(thm) + "\n")
                    count += 1
            except:
                continue
    server._close()
    return count

def main():
    setup_project()
    total_found = 0
    # We aim for ~800 more theorems. GPT-4o typically gives ~30-40 valid/batch.
    # We will do 20 batches of 50.
    for i in range(20):
        print(f"Batch {i+1}/20...")
        thms = generate_theorems_batch(i, 50)
        valid_count = verify_and_save(thms)
        total_found += valid_count
        print(f"  Added {valid_count} valid theorems. Total: {total_found}")
        if total_found >= 800: break

if __name__ == "__main__":
    main()
