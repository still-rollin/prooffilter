#!/usr/bin/env python3
"""PSEB-doable task builders (no re-trace).

Builds T1-T8 from the existing trace only. Label sources are documented in
PSEB_DOABLE.md; the manifest records counts, seed, and split method.

Usage:
    python3 pseb_tasks.py [sample.json] [outdir]
Defaults: ../data/pseb_sample_200.json -> ../data/tasks_sample
"""

import hashlib
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pseb_normalize import (normalize_theorem, ascii_view, serialize_state)
from pseb_splits import file_split, area_of

# ---------------------------------------------------------------------------
# Preparation: normalize once, build indexes
# ---------------------------------------------------------------------------

_BRACKETS = re.compile(r"\[([^\]]*)\]")
_DOTTED = re.compile(r"[A-Za-z_][\w']*(?:\.[A-Za-z_][\w']*)+")
# Hypothesis-like mention head: 1-3 chars, lowercase start, ASCII or
# subscript digits, apostrophe (e.g. h, hf, h1, ih', b with subscript 0).
# Matches the names Lean gives local hypotheses; global declaration
# namespaces are never shaped like this. Escapes are literal backslash-u
# sequences so this file stays pure ASCII.
_HYP_HEAD = re.compile("^[a-z][a-z0-9\\u2080-\\u2089']{0,2}$")


def mine_mentions(tactic):
    """Silver premise mentions: dotted identifiers inside [...] groups.

    Drops two classes of non-premises:
    - `this.`/`self.` heads: tactic-block-local names, not declarations.
    - hypothesis-like heads (1-3 chars, lowercase start, e.g. `h`,
      `hf`, `h1`): dot-notation projections on local hypotheses
      (e.g. `rw [h.map_neg]`), not retrievable global declarations.
    """
    out = []
    for m in _BRACKETS.finditer(tactic or ""):
        for tok in _DOTTED.findall(m.group(1)):
            head = tok.split(".", 1)[0]
            if head in ("this", "self"):
                continue  # tactic-local name, not a declaration
            if _HYP_HEAD.match(head):
                continue  # local-hypothesis dot-notation, not a premise
            if tok not in out:
                out.append(tok)
    return out


def _stmt_hash(statement):
    return hashlib.sha1(
        ascii_view(serialize_state(statement or "")).encode("utf-8")).hexdigest()


def prepare(records):
    """Normalize records and build the indexes every task needs."""
    steps = []          # flat list of usable steps
    for i, rec in enumerate(records):
        norm = normalize_theorem(rec)
        if not norm["ok"]:
            continue
        key = rec.get("theorem_name") or f"record_{i}"
        area = area_of(rec.get("file_path"))
        stmt = norm["statement"]
        for j, st in enumerate(norm["steps"]):
            if not st["state_before"] or not st["tactic"] or not st["state_before_hash"]:
                continue
            steps.append({
                "theorem": key,
                "area": area,
                "statement": stmt,
                "statement_hash": _stmt_hash(stmt),
                "tactic": st["tactic"],
                "state_before": st["state_before_ascii"],
                # Canonical ascii variant (all hyps -> v0, v1, ...) computed
                # from the raw multi-line state during normalization: the
                # hyp-name regex is line-anchored and sees only the first
                # declaration in serialized single-line form. Canonicalization
                # runs before transliteration (transliteration can merge
                # distinct hyp names, e.g. `alpha` and transliterated `alpha`).
                "state_before_canon": st["state_before_canon"],
                "before_hash": st["state_before_hash"],
                "state_after": st["state_after_ascii"] if st.get("state_after") else None,
                "after_hash": st.get("state_after_hash"),
                "mentions": mine_mentions(st["tactic"]),
            })
    # indexes
    state_tactics, pair_tactics = {}, {}
    hash_states, stmt_groups = {}, {}
    all_tactics, all_mentions, all_states = set(), set(), []
    for idx, s in enumerate(steps):
        state_tactics.setdefault(s["before_hash"], set()).add(s["tactic"])
        if s["after_hash"]:
            pair_tactics.setdefault((s["before_hash"], s["after_hash"]),
                                   set()).add(s["tactic"])
        hash_states.setdefault(s["before_hash"], []).append(idx)
        stmt_groups.setdefault(s["statement_hash"], []).append(idx)
        all_tactics.add(s["tactic"])
        all_mentions.update(s["mentions"])
        all_states.append(idx)
    return {
        "steps": steps,
        "state_tactics": state_tactics,
        "pair_tactics": pair_tactics,
        "hash_states": hash_states,
        "stmt_groups": stmt_groups,
        "all_tactics": sorted(all_tactics),
        "all_mentions": sorted(all_mentions),
        "all_states": all_states,
    }


# ---------------------------------------------------------------------------
# Builders. Each returns a list of dicts. rng is a dedicated Random.
# ---------------------------------------------------------------------------

def _sample_other(rng, pool, exclude, k):
    # Oversample indices then filter: O(k + |exclude|), not O(len(pool)).
    # rng.sample on a range is fast even for 300k-step pools.
    n = len(pool)
    m = min(n, k + len(exclude))
    out = []
    for i in rng.sample(range(n), m):
        x = pool[i]
        if x not in exclude:
            out.append(x)
            if len(out) == k:
                break
    return out


def build_t1(prep, test_idx, rng, n_dis=99):
    out = []
    for i in test_idx:
        s = prep["steps"][i]
        if not s["mentions"]:
            continue
        dis = _sample_other(rng, prep["all_mentions"], set(s["mentions"]), n_dis)
        out.append({"task": "t1", "query": s["state_before"],
                    "positives": s["mentions"],
                    "candidates": s["mentions"] + dis})
    return out


def build_t2(prep, test_idx, rng, n_dis=99):
    out = []
    for i in test_idx:
        s = prep["steps"][i]
        pos = sorted(prep["state_tactics"][s["before_hash"]])
        dis = _sample_other(rng, prep["all_tactics"], set(pos), n_dis)
        out.append({"task": "t2", "query": s["state_before"],
                    "positives": pos, "candidates": pos + dis})
    return out


def build_t3(prep, test_idx, rng, n_dis=99):
    out = []
    for i in test_idx:
        s = prep["steps"][i]
        if not s["after_hash"]:
            continue
        pos = sorted(prep["pair_tactics"][(s["before_hash"], s["after_hash"])])
        dis = _sample_other(rng, prep["all_tactics"], set(pos), n_dis)
        out.append({"task": "t3",
                    "query": {"before": s["state_before"],
                              "after": s["state_after"]},
                    "positives": pos, "candidates": pos + dis})
    return out


def build_t4(prep, test_idx, rng, n_dis=99, pos_cap=10):
    out = []
    for i in test_idx:
        s = prep["steps"][i]
        dupes = [j for j in prep["hash_states"][s["before_hash"]] if j != i]
        if not dupes:
            continue
        rng.shuffle(dupes)
        pos = [prep["steps"][j]["state_before"] for j in dupes[:pos_cap]]
        # dedupe identical texts (same theorem, repeated step)
        pos = list(dict.fromkeys(pos))
        dis_idx = _sample_other(
            rng, prep["all_states"],
            set(prep["hash_states"][s["before_hash"]]), n_dis)
        dis = [prep["steps"][j]["state_before"] for j in dis_idx]
        out.append({"task": "t4", "query": s["state_before"],
                    "positives": pos, "candidates": pos + dis})
    return out


def build_t5(prep, test_idx, rng, n_dis=99):
    out = []
    for i in test_idx:
        s = prep["steps"][i]
        group = [j for j in prep["stmt_groups"][s["statement_hash"]]
                 if prep["steps"][j]["theorem"] != s["theorem"]]
        if not group:
            continue
        pos = list(dict.fromkeys(prep["steps"][j]["statement"] for j in group))
        dis_idx = _sample_other(
            rng, prep["all_states"],
            set(prep["stmt_groups"][s["statement_hash"]]), n_dis)
        dis = list(dict.fromkeys(prep["steps"][j]["statement"]
                                 for j in dis_idx))
        out.append({"task": "t5", "query": s["statement"],
                    "positives": pos, "candidates": pos + dis})
    return out


def build_t6(prep, test_idx, rng, n_neg=4):
    out = []
    for i in test_idx:
        s = prep["steps"][i]
        pos_set = prep["state_tactics"][s["before_hash"]]
        out.append({"task": "t6", "state": s["state_before"],
                    "tactic": s["tactic"], "label": 1})
        negs = _sample_other(rng, prep["all_tactics"], pos_set, n_neg)
        for t in negs:
            out.append({"task": "t6", "state": s["state_before"],
                        "tactic": t, "label": 0})
    return out


_W = re.compile(r"[a-z0-9_]+")


def _token_overlap_index(states):
    """Inverted index token -> sorted list of state indices, plus document
    frequencies (for T7 hard-negative mining)."""
    index = {}
    for i, s in enumerate(states):
        for tok in set(_W.findall(s.lower())):
            index.setdefault(tok, []).append(i)
    df = {t: len(p) for t, p in index.items()}
    return index, df


def _hard_negatives(anchor, anchor_hash, index, df, hashes, n, exclude,
                    max_tokens=20, max_df_frac=0.05, max_visits=2000):
    """States with high rare-token overlap but a different canonical hash.

    Only tokens with 1 < df <= max_df_frac * pool size drive the mining:
    tokens occurring in nearly every state (h, n, eq, ...) carry no
    signal and would make the scan near-quadratic at full corpus scale.
    Among the surviving tokens the rarest `max_tokens` of the anchor are
    scanned rarest-first, stopping after `max_visits` posting visits so
    per-anchor work is bounded. Fully deterministic: token order by
    (df, token), states by (-score, index); the anchor and same-hash
    duplicates are excluded.
    """
    max_df = max(2, int(len(hashes) * max_df_frac))
    toks = sorted(
        (t for t in set(_W.findall(anchor.lower()))
         if 1 < df.get(t, 0) <= max_df),
        key=lambda t: (df[t], t))[:max_tokens]
    scores = {}
    visits = 0
    for tok in toks:
        for j in index[tok]:
            if visits >= max_visits:
                break
            visits += 1
            if j == exclude or hashes[j] == anchor_hash:
                continue
            scores[j] = scores.get(j, 0) + 1
        if visits >= max_visits:
            break
    return sorted(scores, key=lambda j: (-scores[j], j))[:n]


def build_t7(prep, test_idx, rng, n_neg=9, n_hard=5):
    # Hard negatives are mined from the test states only: an inverted
    # index over the full 300k-state corpus is too heavy, and the test
    # pool is large enough (30k states) to supply lexically close
    # distractors. Mining uses rare-token overlap only (see
    # _hard_negatives); random fill still comes from the full corpus.
    pool_idx = list(test_idx)
    pool_states = [prep["steps"][i]["state_before"] for i in pool_idx]
    pool_hashes = [prep["steps"][i]["before_hash"] for i in pool_idx]
    index, df = _token_overlap_index(pool_states)
    pool_pos = {g: p for p, g in enumerate(pool_idx)}
    out = []
    for i in test_idx:
        s = prep["steps"][i]
        # Precomputed canonical variant (all hyps -> v0, v1, ...); see prep.
        # Semantically identical to the anchor, superficially different.
        variant = s["state_before_canon"]
        if variant == s["state_before"]:
            continue  # no hypotheses to rename; nothing to test
        hard = _hard_negatives(s["state_before"], s["before_hash"], index,
                               df, pool_hashes, n_hard, pool_pos[i])
        hard_global = [pool_idx[j] for j in hard]
        same_hash = set(prep["hash_states"][s["before_hash"]])
        rand_idx = _sample_other(rng, prep["all_states"],
                                 same_hash | set(hard_global),
                                 n_neg - len(hard_global))
        negs = ([prep["steps"][j]["state_before"] for j in hard_global]
                + [prep["steps"][j]["state_before"] for j in rand_idx])
        out.append({"task": "t7", "anchor": s["state_before"],
                    "positive": variant, "negatives": negs,
                    "n_hard": len(hard_global)})
    return out


def build_t8(prep, test_idx, rng):
    seen = set()
    out = []
    for i in test_idx:
        s = prep["steps"][i]
        if s["statement_hash"] in seen:
            continue
        seen.add(s["statement_hash"])
        out.append({"task": "t8", "statement": s["statement"],
                    "area": s["area"]})
    return out


BUILDERS = {"t1": build_t1, "t2": build_t2, "t3": build_t3, "t4": build_t4,
            "t5": build_t5, "t6": build_t6, "t7": build_t7, "t8": build_t8}

NOTES = {
    "t1": "silver labels: dotted identifiers mined from tactic [...] groups",
    "t2": "positives = all tactics used at this canonical state (multi-positive)",
    "t3": "positives = all tactics for this (before, after) transition",
    "t4": "positives = states with identical canonical hash",
    "t5": "positives = statements with identical canonical hash; may be empty",
    "t6": "weak labels: 1 = tactic used at this state (true); 0 = assumed negative",
    "t7": "positive = canonical renamed variant (hyps -> v0, v1, ...); negatives = 5 rare-token-overlap hard + 4 random",
    "t8": "area = second path component of file_path (e.g. Mathlib/Algebra -> Algebra)",
}


def build_all(records, outdir, seed=0):
    prep = prepare(records)
    keys = [s["theorem"] for s in prep["steps"]]
    # Split whole theorems via file_split on synthetic per-theorem records.
    thm_file = {}
    for rec in records:
        k = rec.get("theorem_name")
        if k:
            thm_file[k] = rec.get("file_path")
    uniq_thm = [{"theorem_name": t, "file_path": thm_file.get(t)}
               for t in dict.fromkeys(keys)]
    assign = file_split(uniq_thm, seed=seed)
    test_thm = {t["theorem_name"] for t in uniq_thm
                if assign[t["theorem_name"]] == "test"}
    test_idx = [i for i, s in enumerate(prep["steps"]) if s["theorem"] in test_thm]

    os.makedirs(outdir, exist_ok=True)
    manifest = {"seed": seed, "split": "file_split",
                "n_theorems": len(uniq_thm),
                "n_test_theorems": len(test_thm),
                "n_usable_steps": len(prep["steps"]),
                "n_test_steps": len(test_idx),
                "tasks": {}}
    for n, (tid, fn) in enumerate(BUILDERS.items()):
        rng = random.Random(seed * 100 + n)
        items = fn(prep, test_idx, rng)
        # Builders emit positives + distractors; shuffle so a candidate's
        # position carries no label information. A separate stream leaves
        # the builders' sampling, and so every item's content, unchanged.
        order_rng = random.Random("pseb-order-%d-%s" % (seed, tid))
        for it in items:
            if "candidates" in it:
                order_rng.shuffle(it["candidates"])
        path = os.path.join(outdir, f"{tid}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        manifest["tasks"][tid] = {"n": len(items), "labels": NOTES[tid],
                                  "file": f"{tid}.jsonl"}
    with open(os.path.join(outdir, "manifest.json"), "w",
              encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    return manifest


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        here, "..", "data", "pseb_sample_200.json")
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
        here, "..", "data", "tasks_sample")
    if not os.path.exists(src):
        alt = os.path.join(here, "pseb_sample_200.json")
        src = alt if os.path.exists(alt) else src
    records = json.load(open(src, encoding="utf-8"))
    m = build_all(records, out)
    for tid, info in m["tasks"].items():
        print(f"{tid}: {info['n']} items  ({info['labels'][:60]}...)")
    print(f"wrote {out}/manifest.json")
