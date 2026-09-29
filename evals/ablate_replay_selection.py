"""Stage ablation over the DeepSeek replay pools, using cached kernel verdicts.

Question: what does each ProofFilter stage contribute to the replay-audit
headline (paper Table 1)? Every reported harness runs at 4.0 kernel
calls/theorem with the beam cap binding, so CCP's widening clause is a
documented no-op and the measured gains should be pure ranking quality.
This script checks that empirically and isolates the guard's contribution
on top of the scorer.

Rules (each selects <=4 per theorem from the SAME 30-candidate replay pools
built by evals/deepseek_replay_audit.make_pool):
  baseline           first-4, no filtering ......................... reference
  symbolic_only      guard -> first-4 ............................. reference
  ccp_v5             guard -> v5 scorer -> CCP top-4 .............. reference
  scorer_only_v5     NO guard; v5 scorer top-4 .................... NEW (guard's value-add)
  guard_scorer_top4  guard -> v5 scorer -> plain top-4, no tau .... NEW (CCP no-op check)

Method: rebuilds the exact replay pools per seed (same builder, same rng
stream as the replay audit), reuses its cached kernel verdicts
(logs/deepseek_replay_state.json, keyed by (statement, candidate) hash and
therefore seed-independent), and tops up any missing verdicts through the
real Lean kernel via evals.kernel_verified_eval.run_batch, saving back to
the shared state file.

FIDELITY CHECK (the load-bearing part): baseline / symbolic_only / ccp_v5
must reproduce the logged per-seed solve rates EXACTLY (same pools, same
code path, same verdicts). If they don't, the pool rebuild diverged and the
NEW rows are untrustworthy -- the script aborts instead of printing numbers.

Usage (Mac, from the repo root):
  source v2env/bin/activate
  export PYTORCH_ENABLE_MPS_FALLBACK=1   # Apple Silicon
  python -m evals.ablate_replay_selection
  ABLATE_SEEDS=0   python -m evals.ablate_replay_selection   # one seed
  ABLATE_N=20      python -m evals.ablate_replay_selection   # smoke test
  ABLATE_NO_TOPUP=1 python -m evals.ablate_replay_selection  # cached only

Env:
  ABLATE_SEEDS    comma-separated replay seeds (default "0,1")
  ABLATE_N        theorems to use, 0 = all (default 0)
  ABLATE_NO_TOPUP if "1", never call the kernel; report coverage only
"""

import json
import os
import random
import sys
import time

sys.path.insert(0, ".")

from evals.deepseek_replay_audit import (
    DATA_FILE, STATE_FILE, make_pool, key_of, load_state, save_state,
)
from evals.kernel_verified_eval import (
    VOCAB_FILE, BATCH_SIZE, BEAM_W, MODELS, Scorer, select, run_batch,
    fast_symbolic_filter,
)

SEEDS = [int(s) for s in os.environ.get("ABLATE_SEEDS", "0,1").split(",") if s.strip()]
N = int(os.environ.get("ABLATE_N", "0"))
NO_TOPUP = os.environ.get("ABLATE_NO_TOPUP", "0") == "1"

# Logged per-seed solve rates (logs/replay_seed{0,1}.log) used for the
# fidelity check: (kernel_solve_pct, gen_recall_pct).
EXPECTED = {
    0: {"baseline": (11.2, 12.8), "symbolic_only": (13.2, 13.7), "ccp_v5": (55.0, 64.2)},
    1: {"baseline": (14.2, 13.7), "symbolic_only": (15.1, 15.1), "ccp_v5": (56.2, 64.6)},
}
REFERENCE_RULES = ("baseline", "symbolic_only", "ccp_v5")


def log(msg):
    print(f"[ablate_replay] {msg}", flush=True)


def find_v5_key():
    for k, p in MODELS.items():
        if os.path.basename(p) == "massive_neural_filter.pth":
            return k
    raise SystemExit(f"no base v5 checkpoint found in MODELS={MODELS}")


def build_pools(seed, n_theorems):
    """Rebuild replay pools EXACTLY as deepseek_replay_audit.main does."""
    theorems = [t for t in json.load(open(DATA_FILE)) if t.get("proof", "").strip()]
    if n_theorems:
        theorems = theorems[:n_theorems]
    rng = random.Random(seed)          # same stream: nothing consumes rng before pools
    all_proofs = [t["proof"] for t in theorems]
    pools = [make_pool(t["proof"], rng, all_proofs) for t in theorems]
    return theorems, pools


def rule_scorer_only_v5(stmt, pool, v5):
    scored = sorted(((c, v5.score(stmt, c)) for c in pool),
                    key=lambda x: x[1], reverse=True)
    return [c for c, _ in scored[:BEAM_W]]


def rule_guard_scorer_top4(stmt, pool, v5):
    passed = [c for c in pool if fast_symbolic_filter(stmt, c)[0]]
    scored = sorted(((c, v5.score(stmt, c)) for c in passed),
                    key=lambda x: x[1], reverse=True)
    return [c for c, _ in scored[:BEAM_W]]


def summarize(rule_name, selections, theorems, verdicts):
    """Pure metrics: (solves, recalls, calls, n_theorems)."""
    solves = recalls = calls = 0
    for (stmt, proof), sel in zip(theorems, selections):
        calls += len(sel)
        recalls += proof in sel
        solves += any(verdicts[key_of(stmt, c)] for c in sel)
    return solves, recalls, calls, len(theorems)


def main():
    t0 = time.time()
    with open(VOCAB_FILE) as f:
        vocab = json.load(f)
    v5_key = find_v5_key()
    log(f"v5 scorer key: {v5_key}; seeds={SEEDS}; n_theorems={'all' if not N else N}")

    state = load_state()
    verdicts = state["verdicts"]
    log(f"cached verdicts: {len(verdicts)}")

    results = {}
    for seed in SEEDS:
        theorems, pools = build_pools(seed, N)
        stmts = [(t["statement"], t["proof"]) for t in theorems]
        log(f"seed {seed}: {len(theorems)} theorems, pools rebuilt")

        scorers = {v: Scorer(p, vocab) for v, p in MODELS.items()}
        v5 = scorers[v5_key]

        selections = {}
        items = list(zip(stmts, pools))  # ((stmt, proof), pool)
        selections["baseline"] = [select(s, p, "baseline", scorers)
                                  for (s, _), p in items]
        selections["symbolic_only"] = [select(s, p, "symbolic_only", scorers)
                                       for (s, _), p in items]
        selections["ccp_v5"] = [select(s, p, "ccp_v5", scorers)
                                for (s, _), p in items]
        selections["scorer_only_v5"] = [rule_scorer_only_v5(s, p, v5)
                                        for (s, _), p in items]
        selections["guard_scorer_top4"] = [rule_guard_scorer_top4(s, p, v5)
                                           for (s, _), p in items]

        # --- top-up: kernel verdicts for any newly selected pair ---------------
        missing = {}
        for rule, sels in selections.items():
            for (stmt, _), sel in zip(stmts, sels):
                for c in sel:
                    k = key_of(stmt, c)
                    if k not in verdicts and k not in missing:
                        missing[k] = (stmt, c)
        log(f"seed {seed}: {len(missing)} selected pairs lack cached verdicts")
        if missing and not NO_TOPUP:
            keys = list(missing)
            for i in range(0, len(keys), BATCH_SIZE):
                batch = [(k, *missing[k]) for k in keys[i:i + BATCH_SIZE]]
                verdicts.update(run_batch(batch))
                save_state(state)
                log(f"  topped up {min(i + BATCH_SIZE, len(keys))}/{len(keys)}")
        elif missing:
            log("  NO_TOPUP=1: leaving them uncounted (coverage < 100%)")

        # --- metrics + fidelity check ------------------------------------------
        seed_res = {}
        for rule, sels in selections.items():
            uncovered = sum(1 for (stmt, _), sel in zip(stmts, sels) for c in sel
                            if key_of(stmt, c) not in verdicts)
            if uncovered:
                log(f"WARNING: rule {rule} has {uncovered} uncovered selections; "
                    f"numbers below are lower bounds")
            solves, recalls, calls, n = summarize(rule, sels, stmts, verdicts)
            seed_res[rule] = {
                "solve_pct": round(100 * solves / n, 1),
                "recall_pct": round(100 * recalls / n, 1),
                "calls_per_thm": round(calls / n, 2),
                "coverage_pct": round(100 * (1 - uncovered / max(calls, 1)), 1),
                "solves": solves, "n": n,
            }
            if rule in REFERENCE_RULES and seed in EXPECTED and not N:
                exp_solve, exp_rec = EXPECTED[seed][rule]
                got_solve, got_rec = seed_res[rule]["solve_pct"], seed_res[rule]["recall_pct"]
                if (got_solve, got_rec) != (exp_solve, exp_rec):
                    raise SystemExit(
                        f"FIDELITY FAILURE seed={seed} rule={rule}: "
                        f"got solve={got_solve}% recall={got_rec}%, "
                        f"logged solve={exp_solve}% recall={exp_rec}%. "
                        f"Pool rebuild diverged from deepseek_replay_audit; aborting.")
        # CCP no-op check: plain top-4 must select exactly what CCP selected
        agree = sum(1 for a, b in zip(selections["ccp_v5"], selections["guard_scorer_top4"])
                    if set(a) == set(b))
        seed_res["ccp_vs_plain_top4_agreement"] = f"{agree}/{len(theorems)}"
        log(f"seed {seed}: CCP vs plain top-4 agreement: {agree}/{len(theorems)}")
        results[str(seed)] = seed_res

    print(f"\n{'rule':<18} | {'seed':<4} | {'kernel solve':<12} | {'gen recall':<10} | calls/thm | coverage")
    print("-" * 88)
    for seed in SEEDS:
        for rule in ("baseline", "symbolic_only", "scorer_only_v5",
                     "guard_scorer_top4", "ccp_v5"):
            r = results[str(seed)][rule]
            print(f"{rule:<18} | {seed:<4} | {r['solve_pct']:5.1f}%       | "
                  f"{r['recall_pct']:5.1f}%     | {r['calls_per_thm']:.2f}     | "
                  f"{r['coverage_pct']:.1f}%")
        print(f"  ccp_vs_plain_top4_agreement: {results[str(seed)]['ccp_vs_plain_top4_agreement']}")

    out = {"seeds": SEEDS, "rules": results,
           "elapsed_s": round(time.time() - t0, 1),
           "note": "reference rows must match logs/replay_seed{0,1}.log exactly; "
                   "scorer_only_v5 isolates the guard's value-add; "
                   "guard_scorer_top4 checks the documented CCP no-op."}
    os.makedirs("logs", exist_ok=True)
    with open("logs/ablate_replay_selection.json", "w") as f:
        json.dump(out, f, indent=2)
    log(f"wrote logs/ablate_replay_selection.json in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
