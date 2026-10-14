#!/usr/bin/env python3
"""Sample T2-T8 items into a human-readable Markdown review file.

Label-validity spot-check: for each task, draws a seeded sample of items
and renders query / positives / a few candidates (or negatives) in plain
text so a reviewer can judge whether the silver labels are sensible.

Usage:
    python3 pseb_spotcheck.py --tasks-dir tasks_full --out spotcheck.md
                              [--per-task 15 --seed 0]

Stdlib only. Deterministic given --seed.
"""

import argparse
import json
import os
import random

TASKS = ["t2", "t3", "t4", "t5", "t6", "t7", "t8"]

GUIDES = {
    "t2": "Given this proof state, is each positive tactic plausibly the right "
          "next step? (positives = all tactics ever used at this exact state)",
    "t3": "Given this before->after transition, does the positive tactic "
          "plausibly explain it?",
    "t4": "Do the positive states really say the same thing as the query "
          "(modulo hypothesis names)?",
    "t5": "Are the positive statements genuine duplicates of the query "
          "statement, or near-miss collisions?",
    "t6": "Label 1 = tactic actually used at this state (should look usable); "
          "label 0 = random other tactic (should usually look wrong). Any 0 "
          "that looks perfectly usable is a false negative worth noting.",
    "t7": "Is the positive really the same state with hypotheses renamed "
          "v0, v1, ...? Do negatives look genuinely different?",
    "t8": "Does the query state look like it belongs to the labelled area "
          "(top-level Mathlib directory)?",
}


def load_sample(path, k, seed):
    rng = random.Random(seed)
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    if len(items) > k:
        items = rng.sample(items, k)
    return items


def shorten(s, n=400):
    s = s.replace("\n", " ")
    return s if len(s) <= n else s[:n] + " [...]"


def render_t6(item):
    # {"task": "t6", "state": ..., "tactic": ..., "label": 0/1}
    return [("state", item.get("state", "")),
            ("tactic", item.get("tactic", "")),
            ("label", str(item.get("label")))]


def render_generic(item):
    rows = []
    q = item.get("query", item.get("anchor", item.get("state",
                item.get("statement", ""))))
    if isinstance(q, dict):
        q = "BEFORE: " + q.get("before", "") + "  AFTER: " + q.get("after", "")
    rows.append(("query", q))
    for key in ("positives", "positive", "candidates", "negatives",
                "tactic", "label", "area", "statement"):
        if key in item:
            v = item[key]
            if isinstance(v, list):
                v = " || ".join(shorten(x, 220) for x in v[:6])
                if len(item[key]) > 6:
                    v += " || ... (%d total)" % len(item[key])
            rows.append((key, v))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks-dir", required=True)
    ap.add_argument("--out", default="spotcheck.md")
    ap.add_argument("--per-task", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tasks", default=",".join(TASKS))
    args = ap.parse_args()

    with open(args.out, "w", encoding="utf-8") as f:
        f.write("# PSEB label spot-check (seed %d, %d per task)\n\n"
                % (args.seed, args.per_task))
        for task in args.tasks.split(","):
            task = task.strip()
            path = os.path.join(args.tasks_dir, task + ".jsonl")
            items = load_sample(path, args.per_task, args.seed)
            f.write("## %s -- %d sampled\n\n" % (task.upper(), len(items)))
            f.write("_%s_\n\n" % GUIDES.get(task, ""))
            for j, it in enumerate(items):
                f.write("### %s #%d\n\n" % (task.upper(), j + 1))
                rows = render_t6(it) if task == "t6" else render_generic(it)
                for name, val in rows:
                    f.write("**%s:** %s\n\n" % (name, shorten(str(val), 600)))
            f.write("\n")
    print("wrote %s" % args.out)


if __name__ == "__main__":
    main()
