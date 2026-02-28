safe_moves = ["intros", "rfl", "simp", "constructor", "intro", "assumption", "cases", "induction", "exists", "split", "left", "right"]

c = "intro h"
cmd = c.split()[0].replace('(','').replace(')','')
print(f"Tactic: {repr(c)}")
print(f"Cmd: {repr(cmd)}")
print(f"In Safe: {cmd in safe_moves}")

c2 = "repeat (cases h)"
cmd2 = c2.split()[0].replace('(','').replace(')','')
print(f"Tactic: {repr(c2)}")
print(f"Cmd: {repr(cmd2)}")
print(f"In Safe: {cmd2 in safe_moves}")
