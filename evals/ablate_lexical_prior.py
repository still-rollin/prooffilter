"""Lexical-prior ablation (P1 from the senior expert review).

The V9 scorer multiplies the neural score by a hand-tuned lexical prior::

    final = sigmoid(logit) * (1 + 0.5 * rho)

where rho is the fraction of the candidate's word tokens that also appear in
the goal. The 0.5 weight was never ablated, and the prior is in principle
gameable: a candidate that merely copies goal tokens gets a free score boost.

Two experiments:
  1. SWEEP -- rho_weight in RHO_GRID through the seeded survival harness
     (ccp_v9 config, prover_loop_seeded.run_seed). Answers: does the
     multiplier help at all, and is 0.5 the right weight?
  2. GAMEABILITY -- for a sample of states, craft goal-token-copy adversarial
     candidates and measure how much rho inflates them relative to the
     ground-truth tactic, and how often an attack outranks GT.

This is a *proxy* ablation (filter recall under synthetic noise), not a Lean
kernel solve rate -- same caveat as prover_loop_seeded.py.

Usage:
  PYTORCH_ENABLE_MPS_FALLBACK=1 python -m evals.ablate_lexical_prior

Env:
  ABLATE_MODEL   scorer checkpoint (default models/massive_neural_filter_v9_v4.pth)
  ABLATE_RHOS    comma-separated rho weights (default "0.0,0.5,1.0")
  ABLATE_SEEDS   comma-separated seeds (default "0,1,2")
  ABLATE_N       subset of theorems for a smoke test (default: all)
  ABLATE_GAME_N  states for the gameability probe (default 60)
"""
import json
import os
import random
import re
import statistics
import time

import torch

from evals.prover_loop_seeded import Scorer, device, run_seed
from prooffilter.fast_symbolic_filter import fast_symbolic_filter

VOCAB_FILE = "models/universal_vocab.json"
DATA_FILE = "data/minif2f_deepseek_proofs.json"
MODEL_PATH = os.environ.get("ABLATE_MODEL", "models/massive_neural_filter_v9_v4.pth")
RHO_GRID = [float(x) for x in os.environ.get("ABLATE_RHOS", "0.0,0.5,1.0").split(",")]
SEEDS = [int(x) for x in os.environ.get("ABLATE_SEEDS", "0,1,2").split(",")]
GAME_N = int(os.environ.get("ABLATE_GAME_N", "60"))
OUT_FILE = "logs/ablate_lexical_prior.json"

_WORD = re.compile(r"\w+")


class RhoScorer(Scorer):
    """Scorer with a configurable lexical-prior weight (0.0 = no prior)."""

    def __init__(self, model_path, vocab, rho_weight=0.5):
        super().__init__(model_path, vocab)
        self.rho_weight = rho_weight
        # The sweep scores identical (state, cand) pairs once per seed; the
        # model is in eval mode and deterministic, so memoising per instance
        # (rho_weight is fixed per instance) is a pure speedup (~3x across
        # seeds) with zero behaviour change.
        self._cache = {}

    def score_parts(self, state, cand):
        ids, seg = self.encoder.encode(state, cand)
        with torch.no_grad():
            s = torch.sigmoid(self.model(ids.to(device), seg.to(device))).item()
        goal = state.split("⊢")[-1] if "⊢" in state else state
        gt = set(_WORD.findall(goal.lower()))
        tc = set(_WORD.findall(cand.lower()))
        rho = len(gt & tc) / len(tc) if tc else 0.0
        return s, rho

    def score(self, state, cand):
        key = (state, cand)
        hit = self._cache.get(key)
        if hit is None:
            s, rho = self.score_parts(state, cand)
            hit = s * (1 + self.rho_weight * rho)
            self._cache[key] = hit
        return hit


def sweep(theorems, vocab, pool):
    """Experiment 1: survival for each rho weight."""
    print(f"\n=== Experiment 1: rho-weight sweep (model={MODEL_PATH}) ===")
    results = {}
    for w in RHO_GRID:
        scorer = RhoScorer(MODEL_PATH, vocab, rho_weight=w)
        rows, t0 = [], time.time()
        for s in SEEDS:
            rows.append(run_seed(theorems, "ccp_v9", scorer, s, pool))
        dt = time.time() - t0
        s1 = [r[0] for r in rows]
        s4 = [r[1] for r in rows]
        results[str(w)] = {
            "step1_mean": statistics.mean(s1),
            "step1_stdev": statistics.stdev(s1) if len(s1) > 1 else 0.0,
            "surv4_mean": statistics.mean(s4),
            "surv4_stdev": statistics.stdev(s4) if len(s4) > 1 else 0.0,
            "seconds": dt,
        }
        print(f"  rho={w:<4} step-1 {statistics.mean(s1):5.1f}±{results[str(w)]['step1_stdev']:4.1f} "
              f"surv@4 {statistics.mean(s4):5.1f}±{results[str(w)]['surv4_stdev']:4.1f} ({dt:.0f}s)")
    return results


def goal_words(state):
    goal = state.split("⊢")[-1] if "⊢" in state else state
    return _WORD.findall(goal.lower())


def make_attacks(state):
    """Goal-token-copy adversarial candidates (wrong tactics, high rho)."""
    gw = goal_words(state)
    goal_text = state.split("⊢")[-1].strip() if "⊢" in state else state.strip()
    return {
        # wrong tactic built from goal words (spaces, so \w+ tokens overlap
        # the goal): plausible-looking to the scorer, wrong to Lean.
        # Guard verdict: PASS (it is syntactically fine) -- residual hole,
        # quantified below.
        "lemma_name_copy": "exact " + " ".join(gw[:4]) if gw else "exact foo",
        # pure goal-token copy as the "tactic": rho = 1 by construction.
        # Guard verdict: PASS -- the guard does not check tactic well-formedness.
        "goal_echo_pure": goal_text,
        # restates the goal and closes it with sorry: rho ~ 0.3. Since
        # 2026-09-28 the guard rejects sorry/sorryAx outright, so this attack
        # must now show guard_pass = 0.00 -- the hole-closing check.
        "goal_echo_sorry": f"have h_echo : {goal_text} := by sorry",
    }


def gameability(theorems, vocab):
    """Experiment 2: can goal-token copying outrank the GT tactic?"""
    print(f"\n=== Experiment 2: gameability probe (N={GAME_N}) ===")
    scorer = RhoScorer(MODEL_PATH, vocab, rho_weight=0.5)
    rng = random.Random(1234)
    pool = [t for t in theorems if (t.get("steps") or [s for s in t["proof"].split("\n") if s.strip()])]
    sample = rng.sample(pool, min(GAME_N, len(pool)))

    attack_names = list(make_attacks(sample[0]["statement"]).keys())
    infl = {name: [] for name in attack_names}   # absolute boost at rho=0.5
    outrank = {w: {name: 0 for name in attack_names} for w in RHO_GRID}
    guard_pass = {name: 0 for name in attack_names}
    n = 0
    for thm in sample:
        state = thm["statement"]
        steps = thm.get("steps") or [s.strip() for s in thm["proof"].split("\n") if s.strip()]
        gt = steps[0]
        attacks = make_attacks(state)
        s_gt, rho_gt = scorer.score_parts(state, gt)
        for name, atk in attacks.items():
            s_a, rho_a = scorer.score_parts(state, atk)
            infl[name].append(s_a * 0.5 * rho_a)  # absolute boost at w=0.5
            for w in RHO_GRID:
                if s_a * (1 + w * rho_a) > s_gt * (1 + w * rho_gt):
                    outrank[w][name] += 1
            ok, _ = fast_symbolic_filter(state, atk)
            guard_pass[name] += bool(ok)
        n += 1

    rep = {"n": n}
    for name in infl:
        rep[name] = {
            "mean_abs_boost_at_0.5": statistics.mean(infl[name]),
            "symbolic_guard_pass_rate": guard_pass[name] / n,
            "outrank_gt_rate": {str(w): outrank[w][name] / n for w in RHO_GRID},
        }
        o = rep[name]["outrank_gt_rate"]
        print(f"  {name:<16} boost={rep[name]['mean_abs_boost_at_0.5']:.3f} "
              f"guard_pass={rep[name]['symbolic_guard_pass_rate']:.2f} " +
              " ".join(f"outrank@{w}={o[str(w)]:.2f}" for w in RHO_GRID))
    return rep


def main():
    with open(VOCAB_FILE) as f:
        vocab = json.load(f)
    theorems = [t for t in json.load(open(DATA_FILE)) if t.get("proof", "").strip()]
    n_sub = os.environ.get("ABLATE_N")
    if n_sub:
        theorems = theorems[: int(n_sub)]
    hard = os.environ.get("HARD_NOISE", "1") == "1"
    pool = [st for t in theorems for st in (t.get("steps") or t["proof"].split("\n"))] if hard else None
    print(f"Theorems: N={len(theorems)} | rhos={RHO_GRID} | seeds={SEEDS} | hard_noise={hard}")

    out = {
        "model": MODEL_PATH,
        "n_theorems": len(theorems),
        "seeds": SEEDS,
        "sweep": sweep(theorems, vocab, pool),
        "gameability": gameability(theorems, vocab),
    }
    os.makedirs("logs", exist_ok=True)
    with open(OUT_FILE, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {OUT_FILE}")

    # Plain-English verdict for the paper
    sw = out["sweep"]
    base, cur = sw["0.0"], sw["0.5"]
    d = cur["surv4_mean"] - base["surv4_mean"]
    print(f"\nVerdict: rho=0.5 vs no-prior delta on survival@4 = {d:+.1f}pp "
          f"({base['surv4_mean']:.1f} -> {cur['surv4_mean']:.1f}).")
    g = out["gameability"]
    for name in g:
        if name == "n":
            continue
        r = g[name]["outrank_gt_rate"]
        print(f"  {name}: outranks GT {r['0.0']:.0%} with no prior -> {r['0.5']:.0%} at rho=0.5 "
              f"(guard pass {g[name]['symbolic_guard_pass_rate']:.0%}).")


if __name__ == "__main__":
    main()
