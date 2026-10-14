#!/usr/bin/env python3
"""Scan the full trace for non-ASCII characters, by field.

The ASCII transliteration table in pseb_normalize.py was built from a
200-theorem Batteries sample. This scans all 64k theorems so the table can
be completed from evidence, not guesswork.

Usage: python3 pseb_scan_symbols.py
Writes: pseb_symbol_inventory.json  (char -> {count, fields})
"""

import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pseb_audit_trace import stream_json_array, TRACE_PATH

OUT = "pseb_symbol_inventory.json"
FIELDS = ("statement", "state_before", "state_after", "tactic")


def main():
    counts = Counter()
    field_of = defaultdict(set)
    n_thm = 0
    for thm in stream_json_array(TRACE_PATH):
        n_thm += 1
        texts = [(thm.get("statement", "") or "", "statement")]
        for st in thm.get("proof_steps", []) or []:
            for f in ("state_before", "state_after", "tactic"):
                texts.append((st.get(f, "") or "", f))
        for text, field in texts:
            for ch in text:
                if ord(ch) > 127:
                    counts[ch] += 1
                    field_of[ch].add(field)
        if n_thm % 10000 == 0:
            print(f"... {n_thm} theorems", flush=True)
    inv = {
        f"U+{ord(ch):04X}": {"char": ch, "count": n,
                             "fields": sorted(field_of[ch])}
        for ch, n in counts.most_common()
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({"theorems_scanned": n_thm, "symbols": inv}, f,
                  indent=1, ensure_ascii=False)
    print(f"theorems={n_thm} distinct_non_ascii={len(inv)}")
    for key in list(inv)[:25]:
        e = inv[key]
        print(f"  {key} {e['char']!r} x{e['count']} {e['fields']}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
