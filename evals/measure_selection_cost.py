"""Selection cost on the current stack: per-candidate latency, pruning, kernel-call savings.

Replaces the stale exp3/exp5 cost figures (synthetic noise pools, V5 base
checkpoint, hard-coded tau) with one honest measurement on the current stack:
the real V9-v4 checkpoint, the real gap-conditioned `select()` path, and
replay-style pools (DeepSeek proof + cross-theorem distractors + malformed +
hallucinated + junk = 30 candidates per theorem).

Measures:
  1. per-candidate latency split into guard / encode / neural-forward /
     lexical, timed with perf_counter around exactly the calls
     `Scorer.score` makes (a one-time assertion checks the timed
     composition equals `scorer.score()`);
  2. pruning: share of the 30-candidate pool that never reaches the kernel;
  3. kernel calls per theorem: 30 for the send-everything baseline vs the
     measured selection width.

Timing honesty: a warm-up pass runs before measurement (MPS kernels compile
lazily), and the neural forward is bracketed by `torch.mps.synchronize()`
when available -- without it perf_counter only measures kernel *launch*,
not execution.

Usage:
  source v2env/bin/activate
  export PYTORCH_ENABLE_MPS_FALLBACK=1   # Apple Silicon
  python -m evals.measure_selection_cost

Env:
  COST_N     theorems to measure (default 100)
  COST_SEED  pool-shuffle seed (default 0)

Writes logs/selection_cost.json and prints the summary table.
"""
import json
import os
import random
import re
import sys
import time

sys.path.insert(0, ".")

import torch

from evals.kernel_verified_eval import MODELS, Scorer, select, fast_symbolic_filter
from evals.prover_loop_seeded import MALFORMED, HALLUCINATED
from prooffilter.device import get_device

DATA_FILE = "data/minif2f_deepseek_proofs.json"
OUT_FILE = "logs/selection_cost.json"
KERNEL_LAT_FILE = "logs/kernel_latency.json"
N = int(os.environ.get("COST_N", "100"))
SEED = int(os.environ.get("COST_SEED", "0"))
N_CROSS, N_JUNK = 8, 9          # pool: 1 + 8 + 8 + 4 + 9 = 30 (mirrors the replay audit)
WARMUP_FORWARDS = 20


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def make_pool(ds_proof, rng, cross_proofs):
    others = [p for p in cross_proofs if p != ds_proof]
    cross = rng.sample(others, min(N_CROSS, len(others)))
    junk = [f"junk_tactic_{rng.randint(100, 9999)}" for _ in range(N_JUNK)]
    pool = [ds_proof] + cross + list(MALFORMED) + list(HALLUCINATED) + junk
    rng.shuffle(pool)
    assert pool.count(ds_proof) == 1
    return pool


def maybe_sync():
    # MPS (and CUDA) launch async; without a sync the timer sees launch, not work.
    sync = getattr(getattr(torch, "mps", None), "synchronize", None)
    if callable(sync):
        sync()


def score_timed(scorer, device, stmt, cand):
    """The exact computation of Scorer.score, timed per stage.

    Returns (ok, final, t_guard, t_encode, t_neural, t_lexical); when the
    guard rejects, ok is False, final is None and the scorer never runs --
    the pipeline's real cost.
    """
    t0 = time.perf_counter()
    ok, _ = fast_symbolic_filter(stmt, cand)
    t_guard = time.perf_counter() - t0
    if not ok:
        return False, None, t_guard, 0.0, 0.0, 0.0

    t0 = time.perf_counter()
    ids, seg = scorer.encoder.encode(stmt, cand)
    t_encode = time.perf_counter() - t0

    t0 = time.perf_counter()
    with torch.no_grad():
        s = torch.sigmoid(scorer.model(ids.to(device), seg.to(device))).item()
    maybe_sync()
    t_neural = time.perf_counter() - t0

    t0 = time.perf_counter()
    goal = stmt.split(":")[-1]
    gt = set(re.findall(r"\w+", goal.lower()))
    tc = set(re.findall(r"\w+", cand.lower()))
    rho = len(gt & tc) / len(tc) if tc else 0
    final = s * (1 + 0.5 * rho)
    t_lexical = time.perf_counter() - t0
    return True, final, t_guard, t_encode, t_neural, t_lexical


def main():
    device = get_device()
    log(f"device={device} n={N} seed={SEED}")
    with open("models/universal_vocab.json") as f:
        vocab = json.load(f)
    scorer = Scorer(MODELS[os.environ.get("COST_MODEL", "v9_v4")], vocab)
    scorers = {"v9_v4": scorer}

    theorems = [t for t in json.load(open(DATA_FILE)) if t.get("proof", "").strip()]
    if N:
        theorems = theorems[:N]
    rng = random.Random(SEED)
    all_proofs = [t["proof"] for t in theorems]

    # Warm-up: MPS compiles kernels lazily; un-warmed timings are fiction.
    log(f"warming up ({WARMUP_FORWARDS} forwards)...")
    ids, seg = scorer.encoder.encode(theorems[0]["statement"], theorems[0]["proof"])
    with torch.no_grad():
        for _ in range(WARMUP_FORWARDS):
            scorer.model(ids.to(device), seg.to(device))
    maybe_sync()

    # One-time drift check: the timed composition must equal Scorer.score.
    # `Scorer.score` never calls the guard, so if the probe theorem's own
    # proof happens to fail it (real DeepSeek proofs routinely trip the
    # guard's length cap), score_timed short-circuits to (False, None) while
    # the unguarded reference still returns a real score -- a false "drift"
    # from picking a bad probe, not an actual timing-composition bug. Use
    # the first theorem whose own proof clears the guard instead.
    probe = next((t for t in theorems if fast_symbolic_filter(t["statement"], t["proof"])[0]), theorems[0])
    stmt0, cand0 = probe["statement"], probe["proof"]
    ok0, final0, *_ = score_timed(scorer, device, stmt0, cand0)
    ref0 = scorer.score(stmt0, cand0)
    assert ok0 and abs(final0 - ref0) < 1e-6, \
        f"timed composition drifted from Scorer.score: {final0} vs {ref0}"
    log("drift check passed: timed composition == Scorer.score")

    t_guard = t_encode = t_neural = t_lexical = 0.0
    n_cands = n_surv = 0
    guard_pass = 0
    sel_widths = []
    pool_size = None
    for i, thm in enumerate(theorems):
        stmt, proof = thm["statement"], thm["proof"]
        pool = make_pool(proof, rng, all_proofs)
        pool_size = pool_size or len(pool)
        assert len(pool) == pool_size, "pool size must be constant across theorems"
        for cand in pool:
            ok, _, tg, te, tn, tl = score_timed(scorer, device, stmt, cand)
            t_guard += tg
            n_cands += 1
            if ok:
                guard_pass += 1
                t_encode += te
                t_neural += tn
                t_lexical += tl
                n_surv += 1
        sel = select(stmt, pool, "ccp_v9_v4", scorers)
        sel_widths.append(len(sel))
        if (i + 1) % 25 == 0:
            log(f"  {i + 1}/{len(theorems)} theorems")

    mean_sel = sum(sel_widths) / len(sel_widths)
    pruned = 1 - mean_sel / pool_size
    surv = max(n_surv, 1)  # degenerate: guard rejected everything
    res = {
        "n_theorems": len(theorems),
        "n_candidates": n_cands,
        "seed": SEED,
        "checkpoint": MODELS[os.environ.get("COST_MODEL", "v9_v4")],
        "device": str(device),
        "per_candidate_ms": {
            # guard runs on every candidate; scorer stages only on survivors.
            # "amortized" spreads scorer cost over all 30 (the pipeline's view).
            "guard": 1000 * t_guard / n_cands,
            "encode_per_survivor": 1000 * t_encode / surv,
            "neural_per_survivor": 1000 * t_neural / surv,
            "lexical_per_survivor": 1000 * t_lexical / surv,
            "scorer_amortized": 1000 * (t_encode + t_neural + t_lexical) / n_cands,
            "total_amortized": 1000 * (t_guard + t_encode + t_neural + t_lexical) / n_cands,
        },
        "guard_pass_rate": guard_pass / n_cands,
        "mean_selected_per_theorem": mean_sel,
        "pruned_fraction": pruned,
        "kernel_calls_per_theorem": {"baseline_send_all": float(pool_size), "filtered": mean_sel},
        "kernel_call_savings_factor": pool_size / mean_sel if mean_sel else None,
    }
    if os.path.exists(KERNEL_LAT_FILE):
        with open(KERNEL_LAT_FILE) as f:
            kl = json.load(f)
        k_ms = kl.get("per_candidate_ms") or kl.get("kernel_ms_per_candidate")
        if k_ms:
            res["measured_kernel_ms_per_candidate"] = k_ms
            filt = res["per_candidate_ms"]["total_amortized"]
            res["wall_clock_per_theorem_ms"] = {
                "baseline": pool_size * k_ms,
                "filtered": pool_size * filt + mean_sel * k_ms,
            }
            res["wall_clock_speedup"] = res["wall_clock_per_theorem_ms"]["baseline"] / \
                res["wall_clock_per_theorem_ms"]["filtered"]

    os.makedirs("logs", exist_ok=True)
    with open(OUT_FILE, "w") as f:
        json.dump(res, f, indent=2)

    pc = res["per_candidate_ms"]
    print("\n--- selection cost (V9-v4, current stack) ---")
    print(f"theorems={res['n_theorems']} candidates={n_cands} "
          f"guard_pass={100 * res['guard_pass_rate']:.1f}%")
    print(f"per-candidate: guard {pc['guard']:.3f} ms | "
          f"encode {pc['encode_per_survivor']:.2f} ms | "
          f"neural {pc['neural_per_survivor']:.2f} ms | "
          f"lexical {pc['lexical_per_survivor']:.3f} ms")
    print(f"amortized total: {pc['total_amortized']:.2f} ms/candidate")
    print(f"selected {mean_sel:.2f}/{pool_size} per theorem -> "
          f"{100 * pruned:.1f}% pruned before the kernel")
    print(f"kernel calls/theorem: {float(pool_size):.1f} -> {mean_sel:.2f} "
          f"({res['kernel_call_savings_factor']:.2f}x fewer)")
    if "wall_clock_speedup" in res:
        w = res["wall_clock_per_theorem_ms"]
        print(f"wall clock/theorem: {w['baseline']:.0f} ms -> {w['filtered']:.0f} ms "
              f"({res['wall_clock_speedup']:.2f}x)")
    else:
        print(f"(run evals.measure_kernel_latency for the wall-clock comparison)")
    print(f"wrote {OUT_FILE}")


if __name__ == "__main__":
    main()
