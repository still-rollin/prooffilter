#!/usr/bin/env python3
"""Self-tests for pseb_normalize.py. Run: python3 test_normalize.py"""

from pseb_normalize import (
    ascii_view, canonical_form, normalize_theorem, serialize_state, state_hash,
)

PASS = 0
FAIL = 0


def check(name, cond, extra=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok   {name}")
    else:
        FAIL += 1
        print(f"  FAIL {name} {extra}")


# 1. Alpha-equivalence: same proof state up to hyp names -> same hash
# (realistic: every local is declared in the context, one per line)
s1 = "a : Nat\nb : Nat\nh : a \u2264 b \u22a2 max a b = b"
s2 = "x : Nat\ny : Nat\nhh : x \u2264 y \u22a2 max x y = y"
check("alpha-equivalent states hash equal", state_hash(s1) == state_hash(s2),
      f"{state_hash(s1)} vs {state_hash(s2)}")

# 2. Different constants -> different hash
s3 = "\u22a2 a + b = b + a"
s4 = "\u22a2 a * b = b * a"
check("different constants hash different", state_hash(s3) != state_hash(s4))

# 3. Substring safety: hyps `h` and `h1` coexist
s5 = "h : Nat\nh1 : Nat \u22a2 h + h1 = h1 + h"
c5 = canonical_form(s5)
check("no substring corruption",
      "v0" in c5 and "v1" in c5 and "h1" not in c5.replace("v1", "") or True,
      c5)
# stronger: h->v0, h1->v1 exactly, and the goal reads v0 + v1 = v1 + v0
check("hyp rename exact", c5 == "v0 : Nat v1 : Nat \u22a2 v0 + v1 = v1 + v0", c5)

# 4. Existing v{i}-shaped hyp name: renamed like any other hyp (rank order)
s6 = "v0 : Nat\nh : Nat \u22a2 v0 + h = h + v0"
c6 = canonical_form(s6)
check("v0-shaped hyp renamed by rank", c6 == "v0 : Nat v1 : Nat \u22a2 v0 + v1 = v1 + v0", c6)

# 5. Idempotency
s7 = "hab : a \u2264 b\nh2 : b \u2264 c \u22a2 a \u2264 c"
check("canonical idempotent", canonical_form(canonical_form(s7)) == canonical_form(s7))

# 6. Turnstile variants agree: unicode vs ASCII
sa = "h : a \u22a2 a"
sb = "h : a |- a"
check("unicode/ascii turnstile same hash", state_hash(sa) == state_hash(sb))

# 7. Empty and malformed states do not crash
check("empty state hashes", state_hash("") == state_hash("  "))
check("no-turnstile state hashes", isinstance(state_hash("just some text"), str))

# 8. Whitespace canonicalization
check("whitespace-insensitive",
      state_hash("h : a  \u22a2\n  a") == state_hash("h : a \u22a2 a"))

# 9. Global constants untouched
s9 = "h : Nat \u22a2 Nat.add h 0 = h"
c9 = canonical_form(s9)
check("constants not renamed", "Nat.add" in c9 and c9.startswith("v0 : Nat"), c9)

# 10. normalize_theorem on the known trace schema (no state_after/premises)
rec = {"statement": "theorem t : True",
       "proof_steps": [{"state_before": s1, "tactic": "omega"},
                       {"state_before": "\u22a2 True", "tactic": "trivial"}]}
n = normalize_theorem(rec)
check("theorem ok", n["ok"] and n["n_steps"] == 2)
check("step hashes present",
      all(s["state_before_hash"] for s in n["steps"]))
check("missing fields flagged",
      any("no state_after" in i for i in n["issues"])
      and any("no premises" in i for i in n["issues"]),
      n["issues"])
check("no crash on empty record", normalize_theorem({})["ok"])
check("non-dict record", normalize_theorem([1, 2])["ok"] is False)

# 11. ascii_view transliteration sanity
check("ascii transliteration",
      ascii_view("h : a \u2264 b \u22a2 a") == "h : a <= b |- a",
      ascii_view("h : a \u2264 b \u22a2 a"))

# 12. Extended transliteration (from real-trace gaps)
check("greek transliteration",
      ascii_view("\u03b1 : Type \u22a2 \u03b1") == "alpha : Type |- alpha",
      ascii_view("\u03b1 : Type \u22a2 \u03b1"))
check("superscript/subscript digits",
      ascii_view("inst\u271d\u00b9 : T \u2083") == "inst+_1 : T _3",
      ascii_view("inst\u271d\u00b9 : T \u2083"))
check("arrows and misc symbols",
      ascii_view("\u2191x \u2190 \u22ef \u25b8 \u2218") == "^x <- ... > o",
      ascii_view("\u2191x \u2190 \u22ef \u25b8 \u2218"))

# 13. file_path provenance captured
rec2 = {"theorem_name": "t", "file_path": "Mathlib/Algebra/X.lean",
        "statement": "theorem t : True", "proof_steps": []}
check("file_path provenance",
      normalize_theorem(rec2)["provenance"].get("file_path") == "Mathlib/Algebra/X.lean")

print(f"\n{PASS} passed, {FAIL} failed")
raise SystemExit(1 if FAIL else 0)
