#!/usr/bin/env python3
"""PSEB trace-gap audit.

Streams backend/raw/mathlib_massive_all.json (~306 MB, top-level JSON array
of theorem records) with stdlib only (no ijson needed, constant memory),
and reports the schema we are actually starting from:

  * theorem count, step count, median steps/theorem
  * union of top-level record keys and per-step keys
  * which fields are present:
      state_before / tactic / state_after / premises / module provenance
  * % of steps with non-empty state_before containing '|-'
  * first/last record key sets (drift check)
  * writes a 200-theorem sample for offline work on the VM

Usage (from repo root):
    python3 pseb_audit_trace.py
"""

import json
import os
import sys
from collections import Counter

TRACE_PATH = "../backend/raw/mathlib_massive_all.json"
OUT_DIR = "."
AUDIT_OUT = os.path.join(OUT_DIR, "pseb_trace_audit.json")
SAMPLE_OUT = os.path.join(OUT_DIR, "pseb_sample_200.json")
SAMPLE_N = 200


def stream_json_array(path, chunk_size=1 << 20):
    """Yield items of a top-level JSON array, one at a time, constant memory."""
    dec = json.JSONDecoder()
    buf = ""
    started = False
    done = False
    with open(path, "r", encoding="utf-8") as f:
        while not done:
            chunk = f.read(chunk_size)
            buf += chunk
            i = 0
            while i < len(buf) and buf[i] in " \t\r\n":
                i += 1
            if not started:
                if i >= len(buf):
                    buf = buf[i:]
                    continue
                if buf[i] != "[":
                    raise ValueError("expected top-level JSON array")
                started = True
                i += 1
            while True:
                while i < len(buf) and buf[i] in " \t\r\n,":
                    i += 1
                if i >= len(buf):
                    break
                if buf[i] == "]":
                    done = True
                    break
                try:
                    obj, end = dec.raw_decode(buf, i)
                except json.JSONDecodeError:
                    break  # truncated value: read more
                yield obj
                i = end
            buf = buf[i:]
            if not chunk and not buf.strip():
                break


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    thm_count = 0
    step_count = 0
    thm_keys = Counter()
    step_keys = Counter()
    state_before_ok = 0
    state_before_with_turnstile = 0
    tactic_ok = 0
    state_after_ok = 0
    premises_ok = 0
    steps_per_thm = []
    first_keys = None
    last_keys = None
    example_thm = None
    example_step = None
    samples = []

    for thm in stream_json_array(TRACE_PATH):
        thm_count += 1
        keys = tuple(sorted(thm.keys()))
        thm_keys[keys] += 1
        first_keys = first_keys or keys
        last_keys = keys
        if example_thm is None:
            example_thm = {k: (str(v)[:120] + "..." if len(str(v)) > 120 else v)
                           for k, v in thm.items()}
        steps = thm.get("proof_steps", []) or []
        steps_per_thm.append(len(steps))
        for st in steps:
            step_count += 1
            sk = tuple(sorted(st.keys()))
            step_keys[sk] += 1
            if example_step is None:
                example_step = {k: (str(v)[:120] + "..." if len(str(v)) > 120 else v)
                                for k, v in st.items()}
            sb = st.get("state_before", "")
            ta = st.get("tactic", "")
            if sb:
                state_before_ok += 1
                if "\u22a2" in sb:
                    state_before_with_turnstile += 1
            if ta:
                tactic_ok += 1
            if st.get("state_after"):
                state_after_ok += 1
            if st.get("premises"):
                premises_ok += 1
        if len(samples) < SAMPLE_N:
            samples.append(thm)
        if thm_count % 5000 == 0:
            print(f"... {thm_count} theorems, {step_count} steps", flush=True)

    steps_per_thm.sort()
    audit = {
        "trace_path": TRACE_PATH,
        "theorems": thm_count,
        "steps": step_count,
        "median_steps_per_theorem": steps_per_thm[len(steps_per_thm) // 2] if steps_per_thm else 0,
        "theorem_key_shapes": [{"keys": list(k), "count": c}
                               for k, c in thm_keys.most_common()],
        "step_key_shapes": [{"keys": list(k), "count": c}
                            for k, c in step_keys.most_common()],
        "steps_with_state_before": state_before_ok,
        "steps_with_turnstile_in_state_before": state_before_with_turnstile,
        "steps_with_tactic": tactic_ok,
        "steps_with_state_after": state_after_ok,
        "steps_with_premises": premises_ok,
        "design_needs": {
            "state_before_present": state_before_ok > 0,
            "tactic_present": tactic_ok > 0,
            "state_after_present": state_after_ok > 0,
            "premises_present": premises_ok > 0,
        },
        "first_record_keys": list(first_keys) if first_keys else [],
        "last_record_keys": list(last_keys) if last_keys else [],
        "example_theorem_key_preview": example_thm,
        "example_step_key_preview": example_step,
    }
    with open(AUDIT_OUT, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)
    with open(SAMPLE_OUT, "w", encoding="utf-8") as f:
        json.dump(samples, f, ensure_ascii=False)
    print(f"theorems={thm_count} steps={step_count}")
    print(f"state_after present on {state_after_ok}/{step_count} steps; "
          f"premises on {premises_ok}/{step_count}")
    print(f"wrote {AUDIT_OUT} ({os.path.getsize(AUDIT_OUT)} bytes)")
    print(f"wrote {SAMPLE_OUT} ({os.path.getsize(SAMPLE_OUT)} bytes)")


if __name__ == "__main__":
    if not os.path.exists(TRACE_PATH):
        sys.exit(f"missing {TRACE_PATH}")
    main()
