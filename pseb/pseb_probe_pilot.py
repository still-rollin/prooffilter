#!/usr/bin/env python3
"""Lean environment probe pilot for hypothesis-like T1 mentions (HEUR_HYP).

Question: which distinct HEUR_HYP mentions (e.g. `h1.realSize_eq`) actually
resolve as global declarations in the pinned Mathlib environment?

Method (batched): collect distinct HEUR_HYP mentions from t1.jsonl positives,
emit one .lean file with `import Mathlib` + one `#check <mention>` per line,
run it once under `lake env lean` in the project dir, and map Lean's
"unknown constant/identifier" errors back to mentions by line number.
Batched because per-mention `lake env lean` would pay process+import startup
(~30-60s) per mention; batching pays it once.

A mention that resolves globally is a plausible retrieval target (keep).
A mention that does not resolve is hypothesis-local or dot-notation on a
local hypothesis -- not retrievable as a declaration (drop candidate).

Usage:
    python3 pseb_probe_pilot.py --t1 tasks_full/t1.jsonl \
        --project-dir .. [--limit 1000]
Writes: probe_results.tsv  (mention, resolves, note)

Stdlib only. Deterministic: mentions sorted.
"""

import argparse
import json
import os
import re
import subprocess
import sys

# NOTE: the pilot's regex (t1_audit_pilot.py) was written with a doubled
# backslash (r"...[a-z\\u2080-\\u2089']..."), which makes the re engine see a
# literal backslash instead of the subscript-digit range AND misses ASCII
# digits, so it never matched h1/ih1/a2 despite the documented intent.
# This is the corrected version: 1-3 chars, lowercase start, ASCII or
# subscript digits, apostrophe.
_HYP = re.compile(r"^[a-z][a-z0-9\u2080-\u2089']{0,2}$")

_MENTION_OK = re.compile(r"^[A-Za-z_][A-Za-z0-9_.'\u0080-\U0010ffff]*$")


def is_heur_hyp(mention):
    first = mention.split(".", 1)[0]
    return (first not in ("this", "self") and _HYP.match(first) is not None
            and "." in mention)


def collect_mentions(t1_path, limit):
    distinct = set()
    with open(t1_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            it = json.loads(line)
            for m in it.get("positives", []):
                if is_heur_hyp(m):
                    distinct.add(m)
    mentions = sorted(distinct)
    if limit and len(mentions) > limit:
        mentions = mentions[:limit]
    # safety: only probe strings that parse as dotted identifiers
    bad = [m for m in mentions if not _MENTION_OK.match(m)]
    if bad:
        print("WARNING: %d mentions look unparsable, skipping e.g. %r"
              % (len(bad), bad[:3]), file=sys.stderr)
        mentions = [m for m in mentions if _MENTION_OK.match(m)]
    return mentions


def write_probe_file(mentions, path):
    with open(path, "w", encoding="utf-8") as f:
        f.write("import Mathlib\n")
        for m in mentions:
            f.write("#check %s\n" % m)


_ERR = re.compile(r"^(.+?):(\d+):\d+:\s*(error|warning):\s*(.*)$")


def parse_lean_output(text, mentions):
    """Map 1-based #check line numbers back to mentions.

    File layout: line 1 = `import Mathlib`, line 1+i = `#check mentions[i-1]`.
    A mention resolves iff its line produced no error.
    """
    failed = {}
    for raw in text.splitlines():
        m = _ERR.match(raw.strip())
        if not m:
            continue
        _, lineno, _kind, msg = m.groups()
        lineno = int(lineno)
        idx = lineno - 2  # line 1 = import
        if 0 <= idx < len(mentions):
            if "unknown constant" in msg or "unknown identifier" in msg:
                failed[idx] = "unresolved"
            else:
                failed[idx] = "other error: " + msg[:120]
    return failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t1", required=True)
    ap.add_argument("--project-dir", required=True)
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--out", default="probe_results.tsv")
    ap.add_argument("--timeout", type=int, default=1200,
                    help="seconds for the single lake env lean run")
    args = ap.parse_args()

    mentions = collect_mentions(args.t1, args.limit)
    print("HEUR_HYP distinct mentions to probe: %d" % len(mentions))
    if not mentions:
        print("nothing to probe")
        return

    probe_path = os.path.join(os.path.dirname(os.path.abspath(args.out)),
                              "probe_batch.lean")
    write_probe_file(mentions, probe_path)
    print("wrote %s" % probe_path)

    proc = subprocess.run(
        ["lake", "env", "lean", probe_path],
        cwd=args.project_dir, capture_output=True, text=True,
        timeout=args.timeout)
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    failed = parse_lean_output(combined, mentions)

    n_ok = 0
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("mention\tresolves\tnote\n")
        for i, m in enumerate(mentions):
            if i in failed:
                f.write("%s\tno\t%s\n" % (m, failed[i]))
            else:
                n_ok += 1
                f.write("%s\tyes\t\n" % m)
    print("resolves: %d/%d  -> %s" % (n_ok, len(mentions), args.out))
    print("lake env lean exit code: %d" % proc.returncode)


if __name__ == "__main__":
    main()
