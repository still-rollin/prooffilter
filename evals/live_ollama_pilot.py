"""Pilot: live tactic generation from a local LLM (qwen3:4b via Ollama), run
through the exact same symbolic + neural + CCP + kernel-verification pipeline
used in evals/kernel_verified_eval.py -- but with REAL model-generated noise
instead of the hand-built 30-candidate synthetic pool.

This directly tests the paper's central efficiency claim (filtering saves
kernel calls in a generate-and-verify loop) against a real, if small, LLM --
the one experiment flagged as missing by every reviewer persona so far.

Pilot scope: first N_PILOT theorems only, K=8 samples each, heavy logging at
every step so failures are visible immediately rather than discovered at the
end of a long run.

Usage:  PYTORCH_ENABLE_MPS_FALLBACK=1 python -m evals.live_ollama_pilot
"""
import json
import sys
import time

import pandas as pd
import requests

sys.path.insert(0, ".")
from evals.kernel_verified_eval import (
    CSV_FILE, VOCAB_FILE, MODELS, LEAN_PROJECT, Scorer, load_state, save_state, run_batch, select,
)
from prooffilter.fast_symbolic_filter import fast_symbolic_filter

OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "qwen2.5:7b"
K = 8
N_PILOT = 10
BEAM_W = 4
TIMEOUT_S = 60
# Deliberately zero-shot: no example tactic names, no answer-space hints. Naming
# the "allowed" tactics would just bias the model toward parroting our own
# hand-picked closer list (exactly what happened with qwen2.5:3b + a grounded
# prompt -- mode collapse onto "ring" regardless of fit). This is meant to
# capture whatever a real generator's natural output distribution looks like.
SYSTEM_PROMPT = "Output ONLY a single Lean 4 tactic that closes the given goal. No explanation."


def log(msg):
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def sample_candidate(goal_state: str, seed: int) -> str:
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Goal: {goal_state}\nTactic:"},
        ],
        "stream": False,
        "options": {"temperature": 0.9, "seed": seed, "num_predict": 80},
    }
    t0 = time.time()
    resp = requests.post(OLLAMA_URL, json=payload, timeout=TIMEOUT_S)
    resp.raise_for_status()
    text = resp.json()["message"]["content"].strip()
    dt = time.time() - t0
    log(f"    sample seed={seed} ({dt:.1f}s): {text[:80]!r}")
    return text


def main():
    log("Loading vocab + models...")
    with open(VOCAB_FILE) as f:
        vocab = json.load(f)
    scorers = {v: Scorer(p, vocab) for v, p in MODELS.items()}
    log("Models loaded.")

    df = pd.read_csv(CSV_FILE)
    statements = [str(s).strip() for s in df["Full_Statement"]]

    state = load_state()
    verdicts = state["verdicts"]
    import os as _os
    override = _os.environ.get("PILOT_INDICES")
    if override:
        valid_idx = [int(x) for x in override.split(",")]
    else:
        valid_idx = [i for i in range(len(statements)) if verdicts.get(f"VAL{i}", False)][:N_PILOT]
    log(f"Pilot theorems: {len(valid_idx)} (indices {valid_idx})")

    results = {}
    for i in valid_idx:
        stmt = statements[i]
        log(f"=== theorem {i}: {stmt[:80]} ===")
        cands = []
        for k in range(K):
            try:
                c = sample_candidate(stmt, seed=1000 * i + k)
                cands.append(c)
            except Exception as e:
                log(f"    ERROR sampling k={k}: {e}")
        cands = list(dict.fromkeys(cands))  # dedupe, preserve order
        log(f"  -> {len(cands)} unique candidates from qwen3:4b")

        symbolic_pass = []
        for c in cands:
            ok, reason = fast_symbolic_filter(stmt, c)
            log(f"    symbolic {'PASS' if ok else 'REJECT'} ({reason}): {c[:70]!r}")
            if ok:
                symbolic_pass.append(c)

        v5_scores = [(c, scorers["v5"].score(stmt, c)) for c in symbolic_pass]
        v5_scores.sort(key=lambda x: -x[1])
        log(f"  V5 ranking: {[(c[:30], round(s,3)) for c, s in v5_scores]}")

        results[i] = {
            "statement": stmt,
            "raw_candidates": cands,
            "symbolic_pass": symbolic_pass,
            "v5_ranking": v5_scores,
        }

    with open("logs/live_ollama_pilot.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    log("Wrote logs/live_ollama_pilot.json")

    log("=== Kernel verification (baseline vs CCP-v5 vs oracle) ===")
    attempts = []
    seen = set()
    selections = {}
    for i, r in results.items():
        cands = r["raw_candidates"]
        baseline_sel = cands[:BEAM_W]
        ccp_sel = select(r["statement"], cands, "ccp_v5", scorers)
        selections[i] = {"baseline": baseline_sel, "ccp": ccp_sel, "all": cands}
        for c in set(baseline_sel) | set(ccp_sel) | set(cands):
            key = f"{i}|||{c}"
            if key not in seen:
                seen.add(key)
                attempts.append((key, r["statement"], c))
    log(f"Verifying {len(attempts)} unique candidates against the real Lean kernel...")
    verdicts = run_batch(attempts)

    log(f"{'thm':<6} {'baseline':<10} {'ccp_v5':<10} {'oracle':<10}")
    b_solved = c_solved = o_solved = 0
    for i, sel in selections.items():
        bs = any(verdicts.get(f"{i}|||{c}", False) for c in sel["baseline"])
        cs = any(verdicts.get(f"{i}|||{c}", False) for c in sel["ccp"])
        os_ = any(verdicts.get(f"{i}|||{c}", False) for c in sel["all"])
        b_solved += bs; c_solved += cs; o_solved += os_
        log(f"{i:<6} {str(bs):<10} {str(cs):<10} {str(os_):<10}")
    n = len(selections)
    log(f"TOTAL: baseline {b_solved}/{n} | ccp_v5 {c_solved}/{n} | oracle {o_solved}/{n}")
    log("PILOT DONE")


if __name__ == "__main__":
    main()
