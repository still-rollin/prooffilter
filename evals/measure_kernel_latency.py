"""Measure the real per-candidate cost of `lake env lean` verification.

The paper's speedup claim currently rests on a *modelled* 15 ms kernel cost.
This script measures the real thing in the exact harness the paper's kernel
numbers come from (evals.kernel_verified_eval.run_batch: ~60 `example`
declarations per `lake env lean` invocation, Mathlib pinned in
envs/algebra_subset).

Protocol:
  1. One warm-up batch (pays one-off elaboration caches; discarded).
  2. Timed batches of BATCH_SIZE=60 (statement, plausible-tactic) pairs;
     per-candidate cost = batch wall time / 60.
  3. Three single-example files to document the cold-start import overhead
     (why the harness batches at all).

Pairs: statements sampled from data/lean_theorems_output (2).csv
(Full_Statement), tactics drawn from the PLAUSIBLE closer set -- the same
kind of candidates the filter actually submits to the kernel.

Usage:
  python -m evals.measure_kernel_latency        # from repo root, v2env active

Env:
  LAT_N_BATCHES   timed batches (default 4 -> 240 attempts)
  LAT_SEED        sampling seed (default 0)

Writes logs/kernel_latency.json and prints the measured per-candidate cost
plus what it implies for the baseline-vs-filtered wall-clock comparison.
"""
import json
import os
import random
import subprocess
import time

import pandas as pd

from evals.kernel_verified_eval import (
    BATCH_SIZE, LEAN_PROJECT, PLAUSIBLE, run_batch,
)

CSV_FILE = "data/lean_theorems_output (2).csv"
N_BATCHES = int(os.environ.get("LAT_N_BATCHES", "4"))
SEED = int(os.environ.get("LAT_SEED", "0"))
OUT_FILE = "logs/kernel_latency.json"


def cold_single(stmt, tac):
    """Time one `lake env lean` invocation on a single example.
    Returns seconds, or None if the invocation fails/times out (never raises:
    a cold-start failure must not lose the timed batch results)."""
    path = os.path.join(LEAN_PROJECT, "kernel_lat_single.lean")
    with open(path, "w") as f:
        f.write(f"import Mathlib\n\nexample {stmt} := by {tac}\n")
    t0 = time.perf_counter()
    try:
        subprocess.run(["lake", "env", "lean", "kernel_lat_single.lean"],
                       cwd=LEAN_PROJECT, capture_output=True, text=True, timeout=900)
    except (subprocess.TimeoutExpired, OSError) as e:
        print(f"[cold] single-example invocation failed: {type(e).__name__}", flush=True)
        return None
    finally:
        if os.path.exists(path):
            os.remove(path)
    return time.perf_counter() - t0


def main():
    df = pd.read_csv(CSV_FILE)
    statements = [str(s).strip() for s in df["Full_Statement"]]
    rng = random.Random(SEED)
    rng.shuffle(statements)

    # warm-up batch (discarded): pays one-off caches
    warm = [(f"WARM{i}", statements[i % len(statements)], PLAUSIBLE[i % len(PLAUSIBLE)])
            for i in range(BATCH_SIZE)]
    print("[warm-up] running one batch (discarded)...", flush=True)
    run_batch(warm)

    # timed batches
    batch_times = []
    total_attempts = 0
    for b in range(N_BATCHES):
        attempts = [
            (f"LAT{b}_{i}", statements[(b * BATCH_SIZE + i) % len(statements)],
             PLAUSIBLE[(b * BATCH_SIZE + i) % len(PLAUSIBLE)])
            for i in range(BATCH_SIZE)
        ]
        t0 = time.perf_counter()
        run_batch(attempts)
        dt = time.perf_counter() - t0
        batch_times.append(dt)
        total_attempts += len(attempts)
        print(f"[batch {b + 1}/{N_BATCHES}] {dt:.1f}s  "
              f"({1000 * dt / len(attempts):.0f} ms/candidate)", flush=True)

    per_cand_s = sum(batch_times) / total_attempts
    print(f"\nAmortised kernel cost: {1000 * per_cand_s:.0f} ms/candidate "
          f"({per_cand_s:.2f}s) over {total_attempts} attempts")

    # cold-start illustration (failures recorded as None, never fatal)
    print("[cold] timing 3 single-example invocations...", flush=True)
    cold = [cold_single(statements[0], PLAUSIBLE[0]) for _ in range(3)]
    cold_ok = [c for c in cold if c is not None]
    if cold_ok:
        print(f"Cold single-example `lake env lean`: "
              f"{[f'{c:.1f}s' for c in cold_ok]} (import overhead, unamortised)")
    else:
        print("Cold single-example invocations all failed; see messages above.")

    # what this implies for the paper's speedup claim
    filter_ms = 4.93  # paper's full-cycle figure; replaced if stage ablation ran
    try:
        stages = json.load(open("logs/ablate_pipeline_stages.json"))
        lat = stages["latency_ms_per_candidate"]
        filter_ms = lat["guard"]["mean_ms"] + lat["neural"]["mean_ms"] + lat["lexical"]["mean_ms"]
        print(f"(using measured filter latency {filter_ms:.2f} ms/candidate from stage ablation)")
    except (OSError, KeyError):
        print(f"(stage ablation not found; using paper figure {filter_ms} ms/candidate)")
    t_kernel_ms = 1000 * per_cand_s
    n_cand, n_sel = 30, 4
    baseline_ms = n_cand * t_kernel_ms
    filtered_ms = n_cand * filter_ms + n_sel * t_kernel_ms
    speedup = baseline_ms / filtered_ms
    print(f"\nWall-clock implication (per theorem, {n_cand} candidates -> {n_sel} selected):")
    print(f"  baseline (no filter): {baseline_ms / 1000:.1f}s")
    print(f"  filtered:             {filtered_ms / 1000:.1f}s")
    print(f"  speedup:              {speedup:.2f}x")

    os.makedirs("logs", exist_ok=True)
    with open(OUT_FILE, "w") as f:
        json.dump({
            "config": {"n_batches": N_BATCHES, "batch_size": BATCH_SIZE, "seed": SEED,
                        "harness": "evals.kernel_verified_eval.run_batch", "lean_project": LEAN_PROJECT},
            "batch_times_s": batch_times,
            "per_candidate_s": per_cand_s,
            "per_candidate_ms": t_kernel_ms,
            "cold_single_s": cold,
            "implied_speedup": {"baseline_s": baseline_ms / 1000, "filtered_s": filtered_ms / 1000,
                                 "speedup": speedup, "filter_ms_per_candidate": filter_ms,
                                 "n_candidates": n_cand, "n_selected": n_sel},
        }, f, indent=2)
    print(f"\nWrote {OUT_FILE}")


if __name__ == "__main__":
    main()
