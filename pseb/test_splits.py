#!/usr/bin/env python3
"""Self-tests for pseb_splits.py. Run: python3 test_splits.py"""

import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pseb_splits import (random_split, file_split, area_split, temporal_split,
                         novel_premise_split, area_of)

_HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE = next((p for p in (os.path.join(_HERE, "pseb_sample_200.json"),
                          os.path.join(_HERE, "..", "data", "pseb_sample_200.json"))
               if os.path.exists(p)), None)
if SAMPLE is None:
    sys.exit("pseb_sample_200.json not found; run `python pseb_audit_trace.py` first.")

PASS, FAIL = 0, 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok   {name}")
    else:
        FAIL += 1
        print(f"  FAIL {name} :: {detail}")


recs = json.load(open(SAMPLE, encoding="utf-8"))

# 1. determinism
check("random deterministic", random_split(recs, 0) == random_split(recs, 0))
check("file deterministic", file_split(recs, 0) == file_split(recs, 0))
check("area deterministic", area_split(recs, 0) == area_split(recs, 0))

# 2. complete + disjoint + roughly on-ratio
for name, fn in [("random", random_split), ("file", file_split)]:
    a = fn(recs, seed=7)
    counts = Counter(a.values())
    check(f"{name} covers all 200", len(a) == 200, counts)
    check(f"{name} train ~80%", 140 <= counts["train"] <= 180, counts)

# 3. file coherence
a = file_split(recs, seed=7)
per_file = {}
for i, r in enumerate(recs):
    key = r.get("theorem_name") or f"record_{i}"
    per_file.setdefault(r.get("file_path"), set()).add(a[key])
check("no file straddles splits", all(len(v) == 1 for v in per_file.values()))

# 4. area labels
check("area_of subject dir", area_of("Mathlib/Algebra/X.lean") == "Algebra")
check("area_of shallow path", area_of("Batteries/WF.lean") == "WF")
check("area_of missing", area_of(None) == "unknown")

# 5. documented gaps raise, never guess
try:
    temporal_split(recs, {})
    check("temporal raises without dates", False)
except ValueError:
    check("temporal raises without dates", True)
try:
    novel_premise_split(recs)
    check("novel-premise raises without premises", False)
except ValueError:
    check("novel-premise raises without premises", True)

# 6. temporal works with dates
dates = {r.get("file_path"): f"2024-{(i % 12) + 1:02d}-01"
         for i, r in enumerate(recs)}
t = temporal_split(recs, dates)
check("temporal with dates covers all", len(t) == 200 and
      Counter(t.values())["train"] == 160)

print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
