"""
ProofFilter — Fast Aggressive Symbolic Guard
=============================================
Zero-latency filter to instantly catch syntactic and 
shallow semantic hallucinations before they reach the Neural model.

Improvements over POC:
- Actually parses the types of the hypotheses to check compatibility.
- Rejects `rw` on non-equalities.
- Rejects `apply` on non-implications.
"""

import re
from typing import Tuple, Dict

def parse_state(state_str: str) -> Tuple[Dict[str, str], str]:
    """
    Splits Lean state into local context (hypotheses + types) and the goal.
    Returns: dict of (hyp_name -> hyp_type), and goal_string
    """
    context = {}
    goal = ""
    lines = state_str.split('\n')
    
    for line in lines:
        if '⊢' in line:
            goal = line.split('⊢')[1].strip()
            break
        
        parts = line.split(':')
        if len(parts) >= 2:
            names_part = parts[0].strip()
            type_part = ":".join(parts[1:]).strip()
            
            # Extract variable names (ignoring brackets)
            for n in names_part.split():
                clean_n = n.strip('()[]{},')
                if clean_n and clean_n[0].islower():
                    context[clean_n] = type_part
    
    return context, goal

def fast_symbolic_filter(state_str: str, tactic_str: str) -> Tuple[bool, str]:
    """
    Returns (True, "Reason") if tactic survives.
    Returns (False, "Reason") if tactic is definitely invalid.
    """
    # === NEW SYNTACTIC SAFEGUARDS ===
    
    # Rule 5: Empty Brackets / Broken Arguments
    if "[]" in tactic_str or "()" in tactic_str or "{}" in tactic_str:
        return False, "syntax_error: empty brackets [] or ()"
        
    # Rule 9: Max Length / Token Guard
    if len(tactic_str) > 300 or len(tactic_str.split()) > 50:
        return False, "spam_guard: tactic exceeds maximum allowed length"
        
    # Rule 10: Parentheses Balance Check
    if tactic_str.count('(') != tactic_str.count(')') or \
       tactic_str.count('[') != tactic_str.count(']') or \
       tactic_str.count('{') != tactic_str.count('}'):
        return False, "syntax_error: unbalanced brackets or parentheses"

    # 1. Parsing
    tokens = tactic_str.replace('[',' ').replace(']',' ').replace(',',' ').split()
    if not tokens: 
        return True, "empty_tactic"
        
    # Rule 6: Broken 'at' structure
    if tokens[-1] == "at":
        return False, "syntax_error: trailing 'at' without target"

    # Rule 7: Duplicate Junk Tokens
    for i in range(len(tokens) - 1):
        if tokens[i] == tokens[i+1] and tokens[i] in ["rw", "apply", "exact", "simp", "left", "right"]:
            return False, f"syntax_error: consecutive duplicate token '{tokens[i]}'"
            
    # Rule 8: Invalid Identifiers
    for t in tokens:
        # If a token starts with a letter but contains weird non-Lean symbols inside
        if len(t) > 1 and t[0].isalpha():
            if any(bad in t for bad in ['$', '#', '&']):
                return False, f"syntax_error: invalid character in identifier '{t}'"
        
    fw = tokens[0]  # First word (the tactic command)
    ctx, goal = parse_state(state_str)
    
    # Extract arguments that look like local hypotheses ('h1', 'x', etc.)
    hyp_args = []
    for t in tokens[1:]:
        # Standard mathlib conv: variables start with a lowercase letter
        if t[0].islower() and t not in ['at', 'with', 'using']:
            hyp_args.append(t)

    # 2. Hard Hallucination Check (Catch non-existent variables)
    ctx_tactics = ["rw", "rewrite", "simp", "simp_all", "exact", "apply", "clear", "revert", "specialize", "cases", "rcases", "induction"]
    if fw in ctx_tactics:
        for hyp in hyp_args:
            if hyp not in ctx:
                import re
                # Only flag as hallucination if it strictly looks like a local hypothesis name (h1, h2, h_fake)
                if re.match(r'^h\d+$', hyp) or hyp.startswith('h_') or hyp in ['hx', 'hy', 'hz', 'hp', 'hq']:
                    return False, f"hallucination: {hyp} not found in state"

    # 3. Missing Argument Check
    if fw in ["rw", "rewrite", "exact", "apply"] and len(tokens) == 1:
        return False, f"missing_args: {fw} requires arguments"

    # 4. Strict Type-Goal Compatibility Checks

    # CONSTRUCTOR: Goal must be And, Iff, Exists (reject Or because it requires left/right)
    if fw == "constructor":
        if "∨" in goal:
            return False, "type_mismatch: constructor on OR goal (use left/right)"

    # LEFT / RIGHT: Goal must be an OR statement
    if fw in ["left", "right"]:
        if "∨" not in goal and "\\/" not in goal:
            return False, f"type_mismatch: {fw} on non-OR goal"

    # 5. Strict Hypothesis-Tactic Compatibility Checks

    # REWRITE (rw): The argument must be an Equality (=) or Iff (↔)
    if fw in ["rw", "rewrite"] and hyp_args:
        first_arg = hyp_args[0]
        # Only check if it's a local variable (in context)
        if first_arg in ctx:
            arg_type = ctx[first_arg]
            if "=" not in arg_type and "↔" not in arg_type and "Iff" not in arg_type and "Eq" not in arg_type:
                return False, f"semantic_mismatch: rw on {first_arg} which is not an equality. Type: {arg_type}"

    # APPLY: The argument must be a function/implication (->, ∀) OR exactly match the goal.
    if fw == "apply" and hyp_args:
        first_arg = hyp_args[0]
        if first_arg in ctx:
            arg_type = ctx[first_arg]
            # It's an implication OR it implies the exact head of the goal
            if "→" not in arg_type and "->" not in arg_type and "∀" not in arg_type:
                # Unless it's an exact match
                if arg_type.strip() != goal.strip():
                    return False, f"semantic_mismatch: apply on {first_arg} which is not an implication. Type: {arg_type}"

    # EXACT: The argument type must be exactly the goal type
    # (Commented out because exact often uses complex expressions we can't perfectly string match)
    # if fw == "exact" and len(hyp_args) == 1:
    #     arg = hyp_args[0]
    #     if arg in ctx:
    #         if ctx[arg].strip() != goal.strip():
    #             return False, "semantic_mismatch: exact argument type does not match goal"

    return True, "safe"

# --- Quick Test ---
if __name__ == "__main__":
    def test(state, tac, expected_pass):
        passed, reason = fast_symbolic_filter(state, tac)
        res = "✅" if passed == expected_pass else "❌"
        print(f"{res} [{expected_pass}] {tac:<15} | Reason: {reason}")

    print("--- Testing Aggressive Symbolic Filter ---")
    st1 = "n : ℕ\nhn : n = 0\n⊢ n + 1 = 1"
    st2 = "P Q : Prop\nh : P\n⊢ P ∨ Q"
    st3 = "A : Type\nf : A → A\nhf : ∀ x, f x = x\n⊢ f a = a"

    # Valid
    test(st1, "rw [hn]", True)
    test(st2, "left", True)
    test(st3, "apply hf", True)
    
    # Hallucinations
    test(st1, "rw [h_fake]", False) 
    test(st1, "exact h2", False)
    
    # Semantic type mismatch
    test(st1, "left", False)            # left on equality
    test(st1, "constructor", True)      # safe fallback (rfl uses constructor)
    test(st2, "rw [h]", False)          # rw on Proposition (P) that isn't Equality
    test(st2, "apply h", False)         # apply on exact proposition that doesn't match goal (P != P v Q)
    test(st1, "intro h", False)         # intro on equality
    
    # New Syntactic Rules
    test(st1, "rw []", False)
    test(st1, "simp ()", False)
    test(st1, "rw hn at", False)
    test(st1, "rw rw hn", False)
    test(st1, "exact h$", False)
    test(st1, "apply (hf", False)

    print("\nSymbolic script done!")
