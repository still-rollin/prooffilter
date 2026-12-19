#!/usr/bin/env python3
"""Self-tests for pseb_baselines.py. Run: python3 test_baselines.py (stdlib only, <1s)."""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pseb_baselines import rank_by_score, run_task

PASS, FAIL = 0, 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok   {name}")
    else:
        FAIL += 1
        print(f"  FAIL {name} :: {detail}")


# 1. ranking respects scores
order = rank_by_score([0.1, 0.9, 0.5], random.Random(0))
check("orders by score", order == [1, 2, 0], f"order={order}")

# 2. ties are broken at random, not by position: with all scores equal,
# index 0 (where builders used to put the positive) must not always win
rng = random.Random(0)
wins = sum(rank_by_score([0.0] * 10, rng)[0] == 0 for _ in range(2000))
check("ties not won by index 0", 100 < wins < 300, f"index 0 first {wins}/2000, expect ~200")

# 3. regression: a positive that shares no tokens with the query ties with
# every distractor at BM25 score 0 and must score like random, not 1.0
items = [{"query": "alpha beta gamma",
          "positives": ["Foo.bar"],
          "candidates": ["Foo.bar"] + [f"Baz.d{i}" for i in range(99)]}
         for _ in range(500)]
res = run_task("t1", items, ["random", "bm25"], seed=0)
check("bm25 all-tie positive scores like random",
      res["bm25"]["recall@1"] < 0.05,
      f"bm25 R@1={res['bm25']['recall@1']:.3f} random={res['random']['recall@1']:.3f}")

# 4. same for T7-style items, whose positive candidates_of puts first
t7 = [{"anchor": "x y z", "positive": "p q", "negatives": [f"n{i} m{i}" for i in range(9)]}
      for _ in range(500)]
res7 = run_task("t7", t7, ["bm25"], seed=0)
check("t7 all-tie positive scores like random",
      res7["bm25"]["accuracy@1"] < 0.2,
      f"bm25 acc@1={res7['bm25']['accuracy@1']:.3f}, chance 0.1")

# 5. deterministic given seed
a = run_task("t1", items[:50], ["bm25"], seed=3)["bm25"]["mrr"]
b = run_task("t1", items[:50], ["bm25"], seed=3)["bm25"]["mrr"]
check("deterministic", a == b, f"{a} vs {b}")

print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
