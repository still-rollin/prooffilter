"""DeepSeek-Prover-V2 replay audit: a live-generator audit without a live generator.

GitHub issue #4 asks for generator -> filter -> real Lean kernel. Live APIs need
keys/endpoints that are unavailable here, and small local models score ~0 on
single-tactic closes (uninformative). This replays a REAL generator's outputs
instead: DeepSeek-Prover-V2's proofs for 438 miniF2F theorems
(data/minif2f_deepseek_proofs.json, source "DeepSeek-Prover-V2 minif2f-solutions").

Per theorem the candidate pool is:
  {DeepSeek's full proof}
  + {full proofs from OTHER theorems}   <- hardest distractors: well-formed,
     realistic length, wrong goal (kills the "filter just prefers long text"
     objection the way length alone cannot)
  + malformed + hallucinated + junk      (30 total, mirroring kernel_verified_eval.py)

Each config (baseline / symbolic_only / ccp_v5 / ccp_v9 / ccp_v9_v4) selects <= W=4 through
evals.kernel_verified_eval.select -- the exact code path behind the paper's
Table 2, so numbers are directly comparable -- and every selected candidate is
submitted to the real Lean 4 kernel in batches (kernel_verified_eval.run_batch,
with its sorry-warning guard: `sorry` never counts as a solve). Kernel verdicts
depend only on (statement, candidate), so each is computed once, cached in
logs/deepseek_replay_state.json, and shared across configs. Re-runs resume.

Metrics per config: kernel solve rate, generator-output recall (was DeepSeek's
proof kept in the selection?), kernel calls per theorem. Oracle: DeepSeek's
proof verified directly -- the pool's achievable ceiling and a sanity check on
the kernel harness itself.

Caveats -- read before citing any number from this script:
- The neural scorer was trained on single proof STEPS; here it scores full
  multi-line proofs, of which it sees the first 64 tokens (the P1 tactic
  token budget). The lexical prior sees the full text. This is a stress test
  outside the scorer's training distribution, not an in-distribution measure.
- DeepSeek's proofs were generated against some Mathlib snapshot; any that no
  longer elaborate under this repo's pinned Mathlib depress the oracle rate.
  That rate is reported, so the ceiling is honest.

Usage:
  source v2env/bin/activate
  export PYTORCH_ENABLE_MPS_FALLBACK=1   # Apple Silicon
  python -m evals.deepseek_replay_audit
  REPLAY_N=20 python -m evals.deepseek_replay_audit   # smoke test

Env:
  REPLAY_N     theorems to audit (default: all with a non-empty proof)
  REPLAY_SEED  candidate-pool shuffling (default 0)
  REPLAY_CONFIGS comma-separated subset of configs, e.g. REPLAY_CONFIGS=ccp_v9_v4
               (default: all five; kernel verdicts are cached, so rerunning
               one new config is cheap)
"""
import hashlib
import json
import os
import random
import statistics
import sys
import time

sys.path.insert(0, ".")
from evals.kernel_verified_eval import (
    VOCAB_FILE, BATCH_SIZE, MODELS, Scorer, select, run_batch,
    fast_symbolic_filter,
)
from evals.prover_loop_seeded import MALFORMED, HALLUCINATED

DATA_FILE = "data/minif2f_deepseek_proofs.json"
STATE_FILE = "logs/deepseek_replay_state.json"
N = int(os.environ.get("REPLAY_N", "0"))          # 0 = all
SEED = int(os.environ.get("REPLAY_SEED", "0"))
N_CROSS, N_JUNK = 8, 9                                # pool: 1 + 8 + 8 + 4 + 9 = 30
# REPLAY_CONFIGS lets a rerun cover one new config only (e.g. the v9_v4
# addition); kernel verdicts are cached in the state file, so selection for
# the other configs is simply skipped, not recomputed.
CONFIGS = [c for c in os.environ.get(
    "REPLAY_CONFIGS", "baseline,symbolic_only,ccp_v5,ccp_v9,ccp_v9_v4").split(",") if c]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def key_of(stmt, cand):
    return hashlib.sha256((stmt + "|||" + cand).encode()).hexdigest()[:16]


def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE) as f:
            return json.load(f)
    return {"verdicts": {}}


def save_state(state):
    os.makedirs("logs", exist_ok=True)
    with open(STATE_FILE, "w") as f:
        json.dump(state, f)


def make_pool(ds_proof, rng, cross_proofs):
    """30 candidates: the generator's proof, cross-theorem full proofs,
    malformed, hallucinated, junk. Shuffled; the good proof appears once."""
    others = [p for p in cross_proofs if p != ds_proof]
    cross = rng.sample(others, min(N_CROSS, len(others)))
    junk = [f"junk_tactic_{rng.randint(100, 9999)}" for _ in range(N_JUNK)]
    pool = [ds_proof] + cross + list(MALFORMED) + list(HALLUCINATED) + junk
    rng.shuffle(pool)
    assert pool.count(ds_proof) == 1, "generator proof must appear exactly once"
    return pool


def main():
    with open(VOCAB_FILE) as f:
        vocab = json.load(f)
    theorems = [t for t in json.load(open(DATA_FILE)) if t.get("proof", "").strip()]
    if N:
        theorems = theorems[:N]
    log(f"theorems={len(theorems)} seed={SEED} configs={CONFIGS}")

    rng = random.Random(SEED)
    all_proofs = [t["proof"] for t in theorems]
    scorers = {v: Scorer(p, vocab) for v, p in MODELS.items()}

    # Sanity: the guard (now sorry-rejecting) runs inside select(); if a
    # DeepSeek proof itself fails the guard, that theorem's gen-recall is
    # structurally capped -- report it rather than letting it hide in the mean.
    guard_fails = [i for i, t in enumerate(theorems)
                   if not fast_symbolic_filter(t["statement"], t["proof"])[0]]
    log(f"oracle proofs passing the symbolic guard: "
        f"{len(theorems) - len(guard_fails)}/{len(theorems)}" +
        (f" (failing idx: {guard_fails[:10]})" if guard_fails else ""))

    state = load_state()
    verdicts = state["verdicts"]
    # Self-documenting run: anyone citing these numbers can see exactly which
    # checkpoint, prior and guard produced them.
    state["config"] = {
        "models": MODELS,   # v9 = v9-elite (legacy headline ckpt); v9_v4 = current default scorer
        "selection": "evals.kernel_verified_eval.select (gap-conditioned pruning, W=4)",
        "prior": "colon-split goal; final = sigmoid * (1 + 0.5*rho), "
                   "via evals.kernel_verified_eval.Scorer.score",
        "guard": "prooffilter.fast_symbolic_filter incl. sorry/sorryAx reject (2026-09-28)",
        "beam_w": 4,
        "seed": SEED,
        "n_theorems": len(theorems),
    }
    save_state(state)

    # --- selection (per config) ------------------------------------------------
    selections = {}   # (thm_idx, config) -> selected list
    oracle_keys = {}  # thm_idx -> key of the DeepSeek proof alone
    for i, thm in enumerate(theorems):
        stmt, proof = thm["statement"], thm["proof"]
        pool = make_pool(proof, rng, all_proofs)
        for cfg in CONFIGS:
            selections[(i, cfg)] = select(stmt, pool, cfg, scorers)
        oracle_keys[i] = key_of(stmt, proof)

    # --- kernel verification (union over configs + oracle, cached) -------------
    todo = {}
    for (i, cfg), sel in selections.items():
        stmt = theorems[i]["statement"]
        for cand in sel:
            k = key_of(stmt, cand)
            if k not in verdicts and k not in todo:
                todo[k] = (stmt, cand)
    for i, thm in enumerate(theorems):
        k = oracle_keys[i]
        if k not in verdicts and k not in todo:
            todo[k] = (thm["statement"], thm["proof"])

    keys = list(todo)
    log(f"kernel verdicts needed: {len(keys)} "
        f"({len(verdicts)} cached)")
    for s in range(0, len(keys), BATCH_SIZE):
        batch = [(k, *todo[k]) for k in keys[s:s + BATCH_SIZE]]
        verdicts.update(run_batch(batch))
        save_state(state)
        log(f"  verified {min(s + BATCH_SIZE, len(keys))}/{len(keys)}")

    # --- metrics ---------------------------------------------------------------
    print(f"\n{'config':<14} | {'kernel solve':<12} | {'gen recall':<10} | kernel calls/thm")
    print("-" * 70)
    oracle_solves = sum(verdicts[oracle_keys[i]] for i in range(len(theorems)))
    for cfg in CONFIGS:
        solves = recalls = calls = 0
        for i, thm in enumerate(theorems):
            stmt, proof = thm["statement"], thm["proof"]
            sel = selections[(i, cfg)]
            calls += len(sel)
            recalls += proof in sel
            solves += any(verdicts[key_of(stmt, c)] for c in sel)
        n = len(theorems)
        print(f"{cfg:<14} | {100 * solves / n:5.1f}%       | "
              f"{100 * recalls / n:5.1f}%     | {calls / n:.1f}")
    n = len(theorems)
    print(f"{'oracle':<14} | {100 * oracle_solves / n:5.1f}%       | "
          f"{'100.0%':<10} | 1.0")
    print("\noracle = DeepSeek proof verified directly (pool ceiling; "
          "also the kernel-harness sanity check)")


if __name__ == "__main__":
    main()
