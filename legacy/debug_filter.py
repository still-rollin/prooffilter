from symbolic_filter_poc import symbolic_filter, get_goal_target

states = [
    "\n\u22a2 \u2200 (n m : Nat), n + m = m + n",
    "\n\u22a2 forall P Q : Prop, P /\\ Q <-> Q /\\ P",
    "\n\u22a2 \u2200 P Q : Prop, P \u2227 Q \u2194 Q \u2227 P"
]

for s in states:
    target = get_goal_target(s)
    keep, reason = symbolic_filter(s, "intros")
    print(f"State: {repr(s)}")
    print(f"Target: {repr(target)}")
    print(f"Intros Keep: {keep}, Reason: {reason}")
    print("-" * 20)
