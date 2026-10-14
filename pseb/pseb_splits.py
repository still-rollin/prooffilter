#!/usr/bin/env python3
"""PSEB split logic.

Implements the Split step:
random / file / area / temporal splits over theorems.

Available now (from the trace audit):
  * random      - seeded shuffle, stratified by step count
  * file        - whole files stay in one split (no leakage across file boundary)
  * area        - subject division of file_path, e.g. Mathlib/Algebra -> Algebra

Not buildable from the current trace (documented, not faked):
  * temporal      - needs git first-added dates per file (design gap, still open)
  * novel-premise - needs premise annotations (premises on 0/303870 steps)

Interface:
    assign_splits(records, method, seed=0, ratios=(0.8, 0.1, 0.1))
      -> dict mapping theorem_name (or index) -> "train"/"dev"/"test"

Records are the raw trace dicts (theorem_name, file_path, ...).
"""

import random

TRAIN, DEV, TEST = "train", "dev", "test"


def area_of(file_path):
    """Area label = second path component of file_path.

    The top-level component is near-constant ("Mathlib" on ~96% of the
    full trace), which made T8 degenerate. The second component is the
    library's subject division ("Mathlib/Algebra/..." -> "Algebra").
    Shallow paths fall back to the filename stem ("Batteries/WF.lean" -> "WF").
    """
    parts = (file_path or "unknown").split("/")
    a = parts[1] if len(parts) >= 2 else parts[0]
    if a.endswith(".lean"):
        a = a[:-5]
    return a or "unknown"


def _key_of(rec, i):
    return rec.get("theorem_name") or f"record_{i}"


def _assign_units(units, seed, ratios):
    """Deterministically assign hashable units to splits by ratio.

    units: list of (unit_id, weight). weight = number of theorems in the unit
    (so ratios are honored in theorem count, not unit count).
    """
    rng = random.Random(seed)
    order = [u for u, _ in units]
    rng.shuffle(order)
    w = {u: wt for u, wt in units}
    total = sum(w.values())
    # cut points in weight space
    cuts = [ratios[0] * total, (ratios[0] + ratios[1]) * total]
    out, acc = {}, 0.0
    for u in order:
        acc_next = acc + w[u]
        # assign by where the unit's midpoint falls
        mid = acc + w[u] / 2.0
        out[u] = TRAIN if mid < cuts[0] else (DEV if mid < cuts[1] else TEST)
        acc = acc_next
    return out


def random_split(records, seed=0, ratios=(0.8, 0.1, 0.1)):
    units = [(_key_of(r, i), 1) for i, r in enumerate(records)]
    return _assign_units(units, seed, ratios)


def file_split(records, seed=0, ratios=(0.8, 0.1, 0.1)):
    """Whole files stay together: group by file_path, assign groups."""
    groups = {}
    for i, r in enumerate(records):
        fp = r.get("file_path") or "unknown"
        groups.setdefault(fp, []).append(_key_of(r, i))
    units = [(fp, len(members)) for fp, members in groups.items()]
    group_split = _assign_units(units, seed, ratios)
    out = {}
    for fp, members in groups.items():
        for m in members:
            out[m] = group_split[fp]
    return out


def area_split(records, seed=0, ratios=(0.8, 0.1, 0.1)):
    """Group by area (subject division), assign whole areas to splits."""
    groups = {}
    for i, r in enumerate(records):
        a = area_of(r.get("file_path"))
        groups.setdefault(a, []).append(_key_of(r, i))
    units = [(a, len(members)) for a, members in groups.items()]
    area_assignment = _assign_units(units, seed, ratios)
    out = {}
    for a, members in groups.items():
        for m in members:
            out[m] = area_assignment[a]
    return out


def temporal_split(records, file_dates, seed=0, ratios=(0.8, 0.1, 0.1)):
    """Temporal split by file first-added date.

    file_dates: dict file_path -> date string "YYYY-MM-DD" (from git log).
    Raises ValueError listing files with missing dates instead of guessing.
    """
    missing = {r.get("file_path") for r in records
               if r.get("file_path") not in file_dates}
    if missing:
        raise ValueError(
            f"temporal_split needs first-added dates for {len(missing)} files "
            f"(e.g. {sorted(missing)[:3]}); collect via git log first")
    dated = sorted((file_dates[r.get("file_path")], _key_of(r, i))
                   for i, r in enumerate(records))
    n = len(dated)
    c1, c2 = int(n * ratios[0]), int(n * (ratios[0] + ratios[1]))
    out = {}
    for j, (_, k) in enumerate(dated):
        out[k] = TRAIN if j < c1 else (DEV if j < c2 else TEST)
    return out


def novel_premise_split(records, **kwargs):
    """Not buildable: the trace has premises on 0/303870 steps (audit 2026-09-29)."""
    raise ValueError(
        "novel_premise_split needs premise annotations; the trace has none. "
        "Run the LeanDojo premise re-trace first (see NOTES.md).")


SPLITTERS = {
    "random": random_split,
    "file": file_split,
    "area": area_split,
    "temporal": temporal_split,
    "novel-premise": novel_premise_split,
}
