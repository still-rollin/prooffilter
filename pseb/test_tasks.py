#!/usr/bin/env python3
"""Self-tests for pseb_tasks.py. Run: python3 test_tasks.py (takes ~10s)."""

import filecmp
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pseb_normalize import normalize_theorem, ascii_view, canonical_form, _hyp_names
from pseb_tasks import prepare, build_all, BUILDERS, area_of

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE = next((p for p in (os.path.join(HERE, "pseb_sample_200.json"),
                          os.path.join(HERE, "..", "data", "pseb_sample_200.json"))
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
OUT = "/tmp/pseb_tasks_test"
m = build_all(recs, OUT, seed=0)

def load(tid):
    return [json.loads(l) for l in open(os.path.join(OUT, f"{tid}.jsonl"),
                                       encoding="utf-8")]

# 1. every builder emits well-formed items
t2 = load("t2")
check("t2 positives within candidates",
      all(set(i["positives"]) <= set(i["candidates"]) for i in t2))
check("t2 distractors capped",
      all(len(i["candidates"]) <= len(i["positives"]) + 99 for i in t2))
t3 = load("t3")
check("t3 query has before+after",
      all(set(i["query"]) == {"before", "after"} for i in t3))

# 1b. candidate position carries no label information (regression: builders
# used to emit positives first, which tie-breaking by index then rewarded)
ranked_tasks = [t for t in ("t1", "t2", "t3", "t4") if load(t)]
first_is_pos = [i["candidates"][0] in set(i["positives"])
                for t in ranked_tasks for i in load(t)]
check("candidates shuffled",
      first_is_pos and sum(first_is_pos) / len(first_is_pos) < 0.5,
      f"positive first in {sum(first_is_pos)}/{len(first_is_pos)}")

# 2. t4 positives really share the query's canonical hash
prep = prepare(recs)
bh_of = {}
for s in prep["steps"]:
    bh_of.setdefault(s["state_before"], s["before_hash"])
t4 = load("t4")
ok = True
for i in t4:
    hq = bh_of.get(i["query"])
    for p in i["positives"]:
        if bh_of.get(p) != hq:
            ok = False
check("t4 positives share query hash", ok and len(t4) > 0, f"n={len(t4)}")

# 3. t6 ratio and labels
t6 = load("t6")
n_pos = sum(1 for i in t6 if i["label"] == 1)
check("t6 1:4 pos:neg", n_pos * 4 == len(t6) - n_pos, f"{n_pos}/{len(t6)}")
check("t6 labels binary", all(i["label"] in (0, 1) for i in t6))

# 4. t7 positives are faithful unicode-first canonical variants, computed
# from the RAW multi-line states (the hyp-name regex is line-anchored; the
# serialized single-line form would expose only the first declaration)
raw_by_anchor = {}
for rec in recs:
    for ps in rec.get("proof_steps", []):
        sb = ps.get("state_before")
        if sb:
            raw_by_anchor.setdefault(ascii_view(sb), sb)
t7 = load("t7")
ok = True
for i in t7:
    raw = raw_by_anchor.get(i["anchor"])
    if raw is None or ascii_view(canonical_form(raw)) != i["positive"]:
        ok = False
        break
check("t7 positives faithful", ok and len(t7) > 0, f"n={len(t7)}")
# 4b. t7 positives rename every hypothesis, not just the first
# (regression test: the serialized single-line form used to expose only
# the first declaration to the line-anchored hyp-name regex)
ok_all = True
for i in t7[:50]:
    raw = raw_by_anchor.get(i["anchor"])
    n_hyps = len(_hyp_names(raw)) if raw else 0
    if n_hyps >= 2 and "v1" not in i["positive"]:
        ok_all = False
        break
check("t7 renames all hyps", ok_all, f"checked {min(50, len(t7))}")
# 4c. t7 hard negatives share rare tokens with the anchor yet are
# canonically different states (the mining criterion: a surface-form
# matcher should confuse them with the anchor, a semantic one not)
from pseb_tasks import _token_overlap_index, _W as _TW
from pseb_splits import file_split
# Reconstruct the test pool exactly as build_all does (seed=0).
_thm_file = {}
for _rec in recs:
    _k = _rec.get("theorem_name")
    if _k:
        _thm_file[_k] = _rec.get("file_path")
_uniq_thm = [{"theorem_name": t, "file_path": _thm_file.get(t)}
             for t in dict.fromkeys(s["theorem"] for s in prep["steps"])]
_assign = file_split(_uniq_thm, seed=0)
_test_thm = {t["theorem_name"] for t in _uniq_thm
             if _assign[t["theorem_name"]] == "test"}
test_idx = [i for i, s in enumerate(prep["steps"]) if s["theorem"] in _test_thm]
pool = [prep["steps"][i]["state_before"] for i in test_idx]
_, _df = _token_overlap_index(pool)
_mdf = max(2, int(len(pool) * 0.05))
def _rare_ov(a, b):
    ta = set(_TW.findall(a.lower()))
    return sum(1 for t in ta & set(_TW.findall(b.lower()))
               if 1 < _df.get(t, 0) <= _mdf)
bh2 = {}
for s in prep["steps"]:
    bh2.setdefault(s["state_before"], s["before_hash"])
n_checked, hash_ok, rare_ok, found = 0, True, 0, 0
for i in t7[:50]:
    nh = i.get("n_hard", 0)
    if not nh:
        continue
    n_checked += 1
    found += nh
    ah = bh2.get(i["anchor"])
    hard, rand = i["negatives"][:nh], i["negatives"][nh:]
    if any(bh2.get(h) == ah for h in hard):
        hash_ok = False
    oh = sum(_rare_ov(i["anchor"], h) for h in hard) / len(hard)
    orr = sum(_rare_ov(i["anchor"], h) for h in rand) / len(rand) if rand else 0
    rare_ok += oh > 0 and oh >= orr
check("t7 hard negs differ in hash", hash_ok and n_checked > 0,
      f"checked={n_checked}")
check("t7 hard negs share rare tokens",
      n_checked > 0 and rare_ok / n_checked > 0.8,
      f"{rare_ok}/{n_checked}")
check("t7 mining finds hard negs", found > 0, f"total_hard={found}")

# 5. t1 positives are dotted identifiers (silver mining rule)
t1 = load("t1")
check("t1 positives dotted",
      all(re.fullmatch(r"[A-Za-z_][\w']*(?:\.[A-Za-z_][\w']*)+", p)
          for i in t1 for p in i["positives"]) and len(t1) > 0,
      f"n={len(t1)}")

# 6. t8 areas non-empty and non-degenerate
t8 = load("t8")
check("t8 areas present", all(i["area"] for i in t8) and len(t8) > 0)
# 6b. area_of uses the subject division, not the near-constant top level
check("area_of depth rule",
      area_of("Mathlib/Algebra/Group/Basic.lean") == "Algebra"
      and area_of("Mathlib/Analysis/SpecialFunctions/Log.lean") == "Analysis"
      and area_of("Batteries/Data/List/Basic.lean") == "Data"
      and area_of("Batteries/WF.lean") == "WF"
      and area_of("Mathlib.lean") == "Mathlib"
      and area_of(None) == "unknown")
# 6c. regression: the old top-level rule was degenerate (the 200-theorem
# Batteries sample collapsed to a single area, and the full trace to
# "Mathlib" on 95.6% of t8). The depth rule must give real label
# diversity on input known to span divisions. (Checked over prepared
# steps, not the test split: file_split keeps whole files together, so
# the 10% test slice of this tiny sample can land in one file.)
from collections import Counter
share = Counter(s["area"] for s in prep["steps"])
top_share = max(share.values()) / len(prep["steps"])
check("t8 label diversity", len(share) >= 3 and top_share < 0.9,
      f"distinct={len(share)} top_share={top_share:.2f}")

# 7. determinism: rebuild byte-identical
build_all(recs, "/tmp/pseb_tasks_test2", seed=0)
det = all(filecmp.cmp(os.path.join(OUT, f"{t}.jsonl"),
                      f"/tmp/pseb_tasks_test2/{t}.jsonl", shallow=False)
          for t in BUILDERS)
check("rebuild byte-identical", det)

# 8. manifest documents label sources
man = json.load(open(os.path.join(OUT, "manifest.json"), encoding="utf-8"))
check("manifest covers t1..t8", set(man["tasks"]) == set(BUILDERS))
check("manifest notes labels", all(v["labels"] for v in man["tasks"].values()))

# 9. mine_mentions drops tactic-local and hypothesis-like heads
from pseb_tasks import mine_mentions
check("mentions keep global",
      mine_mentions("rw [Nat.add_comm, List.map_id]") == ["Nat.add_comm", "List.map_id"])
check("mentions drop this/self",
      mine_mentions("simp only [this.ha, self.ih]") == [])
check("mentions drop hyp heads",
      mine_mentions("rw [h.map_neg, hf.le, h1.realSize_eq, Nat.add_comm]") == ["Nat.add_comm"])
check("mentions empty tactic", mine_mentions("") == [] and mine_mentions(None) == [])

print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
