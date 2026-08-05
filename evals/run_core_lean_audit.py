import openai
import subprocess
import os
import time

# Final CORE Lean Audit (Zero Dependency Theorems)
api_key = __import__("os").environ.get("OPENAI_API_KEY", "")
client = openai.OpenAI(api_key=api_key)

THEOREMS = [
    {"name": "prop_logic_1", "goal": "P Q : Prop |- P ∧ Q -> P", "header": "theorem prop_logic_1 (P Q : Prop) : P ∧ Q → P := by "},
    {"name": "refl_1", "goal": "A : Type, x : A |- x = x", "header": "theorem refl_1 (A : Type) (x : A) : x = x := by "},
    {"name": "prop_logic_2", "goal": "P : Prop |- P -> P", "header": "theorem prop_logic_2 (P : Prop) : P → P := by "}
]

def verify_with_lean(tactic, header):
    lean_file = "core_audit.lean"
    with open(lean_file, "w") as f:
        f.write(header + tactic)
    try:
        # Use direct 'lean' (Lite, no mathlib overhead)
        res = subprocess.run(["lean", lean_file], capture_output=True, text=True, timeout=5)
        return res.returncode == 0
    except: return False

def run_core_audit():
    print("Starting CORE Lean Audit (ProofFilter + Core Logic)...")
    successes = 0
    for th in THEOREMS:
        print(f"\nTheorem: {th['name']}")
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "system", "content": "Output ONLY raw Lean 4 tactic."}, {"role": "user", "content": f"Goal: {th['goal']}"}],
            n=1
        )
        tactic = response.choices[0].message.content.strip().replace("```lean", "").replace("```", "").strip()
        print(f"   Proposal: {tactic}")
        if verify_with_lean(tactic, th['header']):
            print("   [SUCCESS] Verified! ✅")
            successes += 1
        else:
            print("   [FAILED] ❌")
    return successes

if __name__ == "__main__":
    res = run_core_audit()
    print(f"\nFinal Core Accuracy: {res}/3")
