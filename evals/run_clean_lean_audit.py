import openai
import subprocess
import os
import time

# Final LIVE Lean 4 Audit with "Zero-Junk" Prompting + Full Imports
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
    # EXTRA SANITIZATION (In case GPT-4o fails to follow instructions)
    tactic = tactic.replace("```lean", "").replace("```", "").replace("Tactic:", "").strip()
    
    lean_file = "temp_clean_audit.lean"
    with open(lean_file, "w") as f:
        # Full Mathlib.Tactic to ensure 'ring', 'linarith' etc. are found
        f.write(header + tactic)
    
    try:
        # Running 'lean' directly to check for verification success
        res = subprocess.run(["lean", lean_file], capture_output=True, text=True, timeout=10)
        return res.returncode == 0, res.stderr
    except:
        return False, "Process timeout"

def run_clean_audit():
    print("Starting ZERO-JUNK LIVE Lean Audit (GPT-4o CLEANED + Full Imports)...")
    successes = 0
    total = len(THEOREMS)
    
    for th in THEOREMS:
        print(f"\nTheorem: {th['name']}")
        try:
            # 1. GPT-4o Prompt (Strict)
            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "system", "content": "You are a Lean 4 compiler component. Output ONLY the raw next tactic as a single line string. NO markdown, NO explanations."}, 
                          {"role": "user", "content": f"Lean 4 Goal: {th['goal']}"}],
                n=1, temperature=0
            )
            tactic = response.choices[0].message.content.strip()
            print(f"   GPT-4o Proposal: {tactic}")
            
            # 2. Live Verification (Full Imports)
            passed, err = verify_with_lean(tactic, th['header'])
            if passed: 
                print("   [SUCCESS] Verified by Lean Kernel! ✅")
                successes += 1
            else:
                print(f"   [FAILED] Rejection error check in logs... ❌")
            
            time.sleep(0.5)

        except Exception as e:
            print(f"   [ERROR] OpenAI/Lean failed: {e}")

    return successes, total

if __name__ == "__main__":
    passed, total = run_clean_audit()
    print("\n" + "="*50)
    print("ZERO-JUNK LEAN AUDIT RESULTS")
    print("="*50)
    print(f"Theorems Tested: {total}")
    print(f"Verified Proof Successes: {passed}")
    print(f"Final Step-1 Recovery Rate: {(passed/total)*100:.1f}%")
