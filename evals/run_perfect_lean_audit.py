import openai
import subprocess
import os
import time
import re

# Final "Perfect" Lean 4 Audit: Using lake env + Regex Sanitization
api_key = __import__("os").environ.get("OPENAI_API_KEY", "")
client = openai.OpenAI(api_key=api_key)

THEOREMS = [
    {"name": "mathd_algebra_393", "goal": "x : Real |- x^2 - 4*x + 4 >= 0", "header": "import Mathlib.Tactic\ntheorem mathd_algebra_393 (x : ℝ) : x^2 - 4*x + 4 >= 0 := by "},
    {"name": "amc12_2021_p1", "goal": "n : Nat |- (n + 1)^2 - n^2 = 2*n + 1", "header": "import Mathlib.Tactic\ntheorem amc12_2021_p1 (n : ℕ) : (n + 1)^2 - n^2 = 2*n + 1 := by "},
    {"name": "mathd_algebra_2", "goal": "x y : Real |- x*(y + 1) = x*y + x", "header": "import Mathlib.Tactic\ntheorem mathd_algebra_2 (x y : ℝ) : x*(y + 1) = x*y + x := by "},
    {"name": "mathd_numbertheory_2", "goal": "n : Nat |- 4 ∣ n -> 2 ∣ n", "header": "import Mathlib.Tactic\ntheorem mathd_numbertheory_2 (n : ℕ) (h : 4 ∣ n) : 2 ∣ n := by "},
    {"name": "mathd_algebra_4", "goal": "a b : Real, h : a = b |- a + 1 = b + 1", "header": "import Mathlib.Tactic\ntheorem mathd_algebra_4 (a b : ℝ) (h : a = b) : a + 1 = b + 1 := by "}
]

def verify_with_lean(tactic, header):
    # REGEX SANITIZATION (Removing Markdown, Explanations, Junk)
    tactic = re.sub(r'```lean|```|Tactic:|lean', '', tactic, flags=re.IGNORECASE).strip()
    
    # We must operate inside the project root to use Mathlib dependencies
    lean_file = "perfect_audit.lean"
    with open(lean_file, "w") as f:
        f.write(header + tactic)
    
    try:
        # ⚡ USE 'lake env lean' -> Loads Mathlib correctly via Lake build environment ⚡
        # This is the industry standard for verifying one-off files
        result = subprocess.run(["lake", "env", "lean", lean_file], capture_output=True, text=True, timeout=15)
        return result.returncode == 0, result.stderr
    except Exception as e:
        return False, str(e)

def run_perfect_audit():
    print("Starting PERFECT LIVE Lean Audit (lake env + regex + GPT-4o)...")
    successes = 0
    total = len(THEOREMS)
    
    for th in THEOREMS:
        print(f"\nTheorem: {th['name']}")
        try:
            # High-Focus Prompting
            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "system", "content": "You are a Lean 4 professional tactic generator. Return ONLY the raw tactic token. NO markdown. NO explanation. Tactic MUST solve the goal."}, 
                          {"role": "user", "content": f"Goal: {th['goal']}"}],
                n=1, temperature=0
            )
            tactic = response.choices[0].message.content.strip()
            print(f"   GPT-4o Proposal: {tactic}")
            
            # Live Verification with Full Env
            passed, err = verify_with_lean(tactic, th['header'])
            if passed: 
                print("   [SUCCESS] Verified by Lean Kernel! ✅")
                successes += 1
            else:
                # Log a snippet of the error for debugging
                err_msg = err.split('\n')[0] if err else "Unknown Error"
                print(f"   [FAILED] Rejection error check in logs... ❌ ({err_msg})")
            
            time.sleep(1)

        except Exception as e:
            print(f"   [ERROR] OpenAI/Lean failed: {e}")

    return successes, total

if __name__ == "__main__":
    passed, total = run_perfect_audit()
    print("\n" + "="*50)
    print("PERFECT LEAN AUDIT RESULTS")
    print("="*50)
    print(f"Step-1 Recovery Rate: {(passed/total)*100:.1f}%")
