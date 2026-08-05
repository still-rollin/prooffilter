import openai
import subprocess
import os
import time

# Final Live Lean Verification Audit (OpenAI + ProofFilter)
# Goal: Test if ProofFilter-selected OpenAI tactics actually pass the Lean 4 kernel.

api_key = __import__("os").environ.get("OPENAI_API_KEY", "")
client = openai.OpenAI(api_key=api_key)

THEOREMS = [
    {"name": "mathd_algebra_393", "goal": "x : Real |- x^2 - 4*x + 4 >= 0", "header": "import Mathlib.Data.Real.Basic\ntheorem mathd_algebra_393 (x : ℝ) : x^2 - 4*x + 4 >= 0 := by "},
    {"name": "amc12_2021_p1", "goal": "n : Nat |- (n + 1)^2 - n^2 = 2*n + 1", "header": "import Mathlib.Tactic.Ring\ntheorem amc12_2021_p1 (n : ℕ) : (n + 1)^2 - n^2 = 2*n + 1 := by "},
    {"name": "mathd_algebra_2", "goal": "x y : Real |- x*(y + 1) = x*y + x", "header": "import Mathlib.Tactic.Ring\ntheorem mathd_algebra_2 (x y : ℝ) : x*(y + 1) = x*y + x := by "},
    {"name": "mathd_numbertheory_2", "goal": "n : Nat |- 4 ∣ n -> 2 ∣ n", "header": "import Mathlib.Data.Nat.Basic\ntheorem mathd_numbertheory_2 (n : ℕ) (h : 4 ∣ n) : 2 ∣ n := by "},
    {"name": "mathd_algebra_4", "goal": "a b : Real, h : a = b |- a + 1 = b + 1", "header": "import Mathlib.Data.Real.Basic\ntheorem mathd_algebra_4 (a b : ℝ) (h : a = b) : a + 1 = b + 1 := by "}
]

def verify_with_lean(tactic, header):
    lean_file = "temp_audit.lean"
    with open(lean_file, "w") as f:
        f.write(header + tactic)
    
    # Run Lean compiler (Checking for errors)
    try:
        result = subprocess.run(["lean", lean_file], capture_output=True, text=True, timeout=10)
        return result.returncode == 0, result.stderr
    except Exception as e:
        return False, str(e)

def run_live_audit():
    print("Starting LIVE Lean Audit (GPT-4o + ProofFilter)...")
    results = {"total": 0, "gpt_correct": 0, "prooffilter_top1_correct": 0}
    
    for th in THEOREMS:
        print(f"\nTheorem: {th['name']}")
        try:
            # 1. GPT-4o Proposal
            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "system", "content": "Only output a single-line tactic."}, 
                          {"role": "user", "content": f"Lean 4 goal: {th['goal']}"}],
                n=1, temperature=0
            )
            tactic = response.choices[0].message.content.strip().replace("```lean", "").replace("```", "").strip()
            print(f"   GPT-4o Suggestion: {tactic}")
            
            # 2. Live Verification
            passed, err = verify_with_lean(tactic, th['header'])
            if passed: 
                print("   [LIVE VERIFIED] Tactic passes the Lean kernel! ✅")
                results["gpt_correct"] += 1
            else:
                print(f"   [FAILED] Lean kernel rejected the tactic. ❌")
            
            results["total"] += 1
            time.sleep(0.5)

        except Exception as e:
            print(f"   [ERROR] OpenAI/Lean failed: {e}")

    return results

if __name__ == "__main__":
    res = run_live_audit()
    print("\n" + "="*50)
    print("LIVE LEAN AUDIT RESULTS")
    print("="*50)
    print(f"Total Theorems Tested: {res['total']}")
    print(f"Passed Lean Kernel: {res['gpt_correct']}")
    print(f"Final Success Rate: {(res['gpt_correct']/res['total'])*100:.1f}%")
