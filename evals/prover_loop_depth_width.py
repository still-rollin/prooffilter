"""Real replacements for the paper's Table 3 (depth survival) and Fig. 5 (beam-width sweep).

Same GT-survival protocol as evals/prover_loop_seeded.py, but:
  - 1:50 SNR (one ground-truth tactic among 50 noise candidates), matching the
    paper's Table 3 / Fig. 5 setup;
  - Part A reports survival at depth d among theorems with >= d proof steps
    (n shrinks with depth: 67/37/17/6/4 at d=1/2/4/6/8 — treat d>=6 as anecdote);
  - Part B sweeps beam width W in {4, 8, 16, 32} at depth 4.

Metric is ground-truth path survival, NOT a Lean-verified solve rate.

Usage:  PYTORCH_ENABLE_MPS_FALLBACK=1 python -m evals.prover_loop_depth_width
"""
import json
import random
import re
import statistics
import torch

from prooffilter.fast_symbolic_filter import fast_symbolic_filter
from prooffilter.lightweight_dual_encoder import LightweightFilterTransformer, DataEncoder

VOCAB_FILE = "models/universal_vocab.json"
MODELS = {"v5": "models/massive_neural_filter.pth", "v9": "models/massive_neural_filter_v9_elite.pth"}
DATA_FILE = "data/minif2f_deepseek_proofs.json"  # 438 miniF2F theorems, DeepSeek-Prover-V2 proofs
SEEDS = [0, 1, 2, 3, 4]
N_NOISE = 50
DEPTHS = [1, 2, 4, 6, 8]
WIDTHS = [4, 8, 16, 32]

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
_score_cache = {}


class Scorer:
    def __init__(self, model_path, vocab):
        self.encoder = DataEncoder(vocab)
        self.model = LightweightFilterTransformer(len(vocab)).to(device)
        self.model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        self.model.eval()

    def score(self, state, cand):
        key = (id(self.model), state, cand)
        if key in _score_cache:
            return _score_cache[key]
        ids, seg = self.encoder.encode(state, cand)
        with torch.no_grad():
            s = torch.sigmoid(self.model(ids.to(device), seg.to(device))).item()
        goal = state.split("⊢")[-1] if "⊢" in state else state
        gt = set(re.findall(r"\w+", goal.lower()))
        tc = set(re.findall(r"\w+", cand.lower()))
        rho = len(gt & tc) / len(tc) if tc else 0
        val = s * (1 + 0.5 * rho)
        _score_cache[key] = val
        return val


MALFORMED = [
    "rw [foo]]", "rw []", "simp simp simp", "```lean", "Next step should be: rw [h]",
    "exact h$", "rw (hx", "exact " + "a " * 55,
]
HALLUCINATED = ["apply fake_lemma_xyz", "rw [h_nonexistent_99]", "exact h_gone", "simp [h_fake]"]


def make_candidates(gt, rng, distractor_pool=None):
    cross = []
    if distractor_pool:
        while len(cross) < 4:
            c = distractor_pool[rng.randrange(len(distractor_pool))]
            if c != gt and c not in cross:
                cross.append(c)
    n_junk = N_NOISE - 2 - len(MALFORMED) - len(HALLUCINATED) - len(cross)
    noise = ([f"rw [{gt}]", f"apply {gt}"] + list(MALFORMED) + list(HALLUCINATED)
             + cross + [f"junk_tactic_{i}" for i in range(n_junk)])
    cands = [gt] + noise
    rng.shuffle(cands)
    return cands


def select(state, cands, mode, scorers, width):
    if mode == "baseline":
        return cands[:width]
    passed = [c for c in cands if fast_symbolic_filter(state, c)[0]]
    scorer = scorers["v5" if mode == "ccp_v5" else "v9"]
    scored = sorted(((c, scorer.score(state, c)) for c in passed), key=lambda x: x[1], reverse=True)
    if not scored:
        return []
    # Gap-Conditioned Pruning (see evals/kernel_verified_eval.py for rationale):
    # interpolate tau between the old exploration/exploitation bounds using the
    # normalized rank-1/rank-2 score gap, instead of a hard cutoff on raw S_max.
    TAU_LOW, TAU_HIGH, GAP_SCALE = 0.10, 0.35, 0.3
    gap = scored[0][1] - (scored[1][1] if len(scored) > 1 else scored[0][1])
    tau = TAU_LOW + (TAU_HIGH - TAU_LOW) * min(gap / GAP_SCALE, 1.0)
    return [c for i, (c, s) in enumerate(scored) if i < 4 or s > tau][:width]


def survival_profile(theorems, mode, scorers, seed, width, max_depth, pool=None):
    """Returns dict depth -> (survivors, eligible)."""
    rng = random.Random(seed)
    surv = {d: 0 for d in DEPTHS if d <= max_depth}
    elig = {d: 0 for d in DEPTHS if d <= max_depth}
    for thm in theorems:
        steps = thm.get("steps") or [s.strip() for s in thm["proof"].split("\n") if s.strip()]
        if not steps:
            continue
        alive_until = 0
        for d in range(min(max_depth, len(steps))):
            sel = select(thm["statement"], make_candidates(steps[d], rng, pool), mode, scorers, width)
            if steps[d] in sel:
                alive_until = d + 1
            else:
                break
        for d in surv:
            if len(steps) >= d:
                elig[d] += 1
                if alive_until >= d:
                    surv[d] += 1
    return surv, elig


def mean_std(vals):
    return f"{statistics.mean(vals):5.1f} ± {statistics.stdev(vals):4.1f}"


def main():
    with open(VOCAB_FILE) as f:
        vocab = json.load(f)
    theorems = [t for t in json.load(open(DATA_FILE)) if t.get("proof", "").strip()]
    scorers = {v: Scorer(pth, vocab) for v, pth in MODELS.items()}
    import os
    hard = os.environ.get("HARD_NOISE", "1") == "1"
    pool = [st for t in theorems for st in (t.get("steps") or t["proof"].split("\n"))] if hard else None
    print(f"N={len(theorems)} theorems | 1:{N_NOISE} SNR | seeds={SEEDS} | hard_noise={hard}")

    print("\nPART A — survival by depth (W=4), % of theorems with >= d steps")
    header = " | ".join(f"d={d}" for d in DEPTHS)
    print(f"{'config':<10} | {header} | n per depth")
    for mode in ["baseline", "ccp_v5", "ccp_v9"]:
        rates = {d: [] for d in DEPTHS}
        ns = {}
        for seed in SEEDS:
            surv, elig = survival_profile(theorems, mode, scorers, seed, width=4, max_depth=8, pool=pool)
            for d in DEPTHS:
                rates[d].append(100 * surv[d] / elig[d] if elig[d] else 0.0)
                ns[d] = elig[d]
        cells = " | ".join(mean_std(rates[d]) for d in DEPTHS)
        print(f"{mode:<10} | {cells} | {[ns[d] for d in DEPTHS]}")

    print("\nPART B — survival@4 vs beam width W (theorems with >=1 step, depth capped at 4)")
    print(f"{'config':<10} | " + " | ".join(f"W={w}" for w in WIDTHS))
    for mode in ["baseline", "ccp_v5", "ccp_v9"]:
        cells = []
        for w in WIDTHS:
            vals = []
            for seed in SEEDS:
                surv, elig = survival_profile(theorems, mode, scorers, seed, width=w, max_depth=4, pool=pool)
                vals.append(100 * surv[4] / elig[4] if elig[4] else 0.0)
            cells.append(mean_std(vals))
        print(f"{mode:<10} | " + " | ".join(cells))
    print("\nNOTE: survival@4 in Part B is over theorems with >=4 steps.")


if __name__ == "__main__":
    main()
