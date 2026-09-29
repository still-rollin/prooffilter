"""Seeded, full-set prover-loop survival experiment (honest version of Tables 2/5).

Runs every proof-bearing miniF2F theorem in the repo (N=67) through a depth-4,
width-4 beam search where each step presents the ground-truth tactic among 29
synthetic noise candidates. A path "survives" a step if the GT tactic is kept by
the selection policy; "survival@4" is the fraction of theorems whose GT path
survives every step. This is filter recall under synthetic noise — NOT a Lean
kernel solve rate.

Configurations mirror the paper's Table 5:
  baseline        first-W of the shuffled candidates (no filtering)
  symbolic_only   symbolic guard, then first-W survivors
  greedy_v9       V9 neural ranking, fixed top-1 (no CCP / rank-safety)
  ccp_v5          full pipeline (symbolic + neural + lexical + CCP + rank-safety), V5
  ccp_v9          same, V9

Usage:  PYTORCH_ENABLE_MPS_FALLBACK=1 python -m evals.prover_loop_seeded
"""
import json
import random
import statistics
import torch

from prooffilter.device import get_device
from prooffilter.fast_symbolic_filter import fast_symbolic_filter
from prooffilter.lightweight_dual_encoder import LightweightFilterTransformer, DataEncoder

VOCAB_FILE = "models/universal_vocab.json"
MODELS = {"v5": "models/massive_neural_filter.pth", "v9": "models/massive_neural_filter_v9_elite.pth"}
DATA_FILE = "data/minif2f_deepseek_proofs.json"  # 438 miniF2F theorems, DeepSeek-Prover-V2 proofs
SEEDS = [0, 1, 2, 3, 4]
BEAM_W = 4
MAX_DEPTH = 4
N_NOISE = 29

device = get_device()


class Scorer:
    def __init__(self, model_path, vocab):
        self.encoder = DataEncoder(vocab)
        self.model = LightweightFilterTransformer(len(vocab)).to(device)
        self.model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        self.model.eval()

    def score(self, state, cand):
        import re
        ids, seg = self.encoder.encode(state, cand)
        with torch.no_grad():
            s = torch.sigmoid(self.model(ids.to(device), seg.to(device))).item()
        goal = state.split("⊢")[-1] if "⊢" in state else state
        gt = set(re.findall(r"\w+", goal.lower()))
        tc = set(re.findall(r"\w+", cand.lower()))
        rho = len(gt & tc) / len(tc) if tc else 0
        return s * (1 + 0.5 * rho)


MALFORMED = [
    "rw [foo]]", "rw []", "simp simp simp", "```lean", "Next step should be: rw [h]",
    "exact h$", "rw (hx", "exact " + "a " * 55,
]
HALLUCINATED = ["apply fake_lemma_xyz", "rw [h_nonexistent_99]", "exact h_gone", "simp [h_fake]"]


def make_candidates(gt, rng, distractor_pool=None):
    """Noise mix mirrors real generator failure modes: mutated GT, malformed
    syntax (caught by the symbolic guard), hallucinated identifiers, junk, and
    -- hardest of all -- real proof steps from OTHER theorems (plausible,
    well-formed, wrong context), which is what LLM generators actually emit."""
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


def select(state, cands, mode, scorer):
    if mode == "baseline":
        return cands[:BEAM_W]
    if mode == "symbolic_only":
        return [c for c in cands if fast_symbolic_filter(state, c)[0]][:BEAM_W]
    passed = [c for c in cands if fast_symbolic_filter(state, c)[0]]
    scored = sorted(((c, scorer.score(state, c)) for c in passed), key=lambda x: x[1], reverse=True)
    if not scored:
        return []
    if mode.startswith("greedy"):
        return [c for c, _ in scored[:1]]
    # Gap-Conditioned Pruning (see evals/kernel_verified_eval.py for rationale):
    # interpolate tau between the old exploration/exploitation bounds using the
    # normalized rank-1/rank-2 score gap, instead of a hard cutoff on raw S_max.
    TAU_LOW, TAU_HIGH, GAP_SCALE = 0.10, 0.35, 0.3
    gap = scored[0][1] - (scored[1][1] if len(scored) > 1 else scored[0][1])
    tau = TAU_LOW + (TAU_HIGH - TAU_LOW) * min(gap / GAP_SCALE, 1.0)
    # NOTE: the trailing [:BEAM_W] deliberately caps selection at the beam
    # budget (Rank-Safety). The `s > tau` widening clause above therefore
    # cannot take effect in this harness by design: at W=4 the top-4 already
    # saturate the kernel budget, so CCP is provably a no-op at this width
    # (see REPRODUCIBILITY.md). Widening only becomes observable in harnesses
    # that permit more than W selections (e.g. the W=4->8 sweep in
    # evals/prover_loop_depth_width.py).
    return [c for i, (c, s) in enumerate(scored) if i < BEAM_W or s > tau][:BEAM_W]


def run_seed(theorems, mode, scorer, seed, distractor_pool=None):
    rng = random.Random(seed)
    step1 = surv4 = 0
    nodes = 0
    for thm in theorems:
        steps = thm.get("steps") or [s.strip() for s in thm["proof"].split("\n") if s.strip()]
        if not steps:
            continue
        alive = True
        for d in range(min(MAX_DEPTH, len(steps))):
            sel = select(thm["statement"], make_candidates(steps[d], rng, distractor_pool), mode, scorer)
            nodes += len(sel)
            ok = steps[d] in sel
            if d == 0 and ok:
                step1 += 1
            if not ok:
                alive = False
                break
        if alive:
            surv4 += 1
    n = len(theorems)
    return 100 * step1 / n, 100 * surv4 / n, nodes / n


def main():
    with open(VOCAB_FILE) as f:
        vocab = json.load(f)
    theorems = [t for t in json.load(open(DATA_FILE)) if t.get("proof", "").strip()]
    import os
    hard = os.environ.get("HARD_NOISE", "1") == "1"
    pool = [st for t in theorems for st in (t.get("steps") or t["proof"].split("\n"))] if hard else None
    print(f"Theorems: N={len(theorems)} | seeds={SEEDS} | W={BEAM_W} D={MAX_DEPTH} | 1:{N_NOISE} SNR | hard_noise={hard}")
    scorers = {v: Scorer(p, vocab) for v, p in MODELS.items()}
    configs = [("baseline", None), ("symbolic_only", None), ("greedy_v9", "v9"),
               ("ccp_v5", "v5"), ("ccp_v9", "v9")]

    print(f"\n{'config':<14} | {'step-1 recovery':<18} | {'survival@4':<18} | nodes/thm")
    print("-" * 72)
    for mode, mv in configs:
        rows = [run_seed(theorems, mode, scorers.get(mv), s, pool) for s in SEEDS]
        s1 = [r[0] for r in rows]; s4 = [r[1] for r in rows]; nd = [r[2] for r in rows]
        fmt = lambda xs: f"{statistics.mean(xs):5.1f} ± {statistics.stdev(xs):4.1f}"
        print(f"{mode:<14} | {fmt(s1):<18} | {fmt(s4):<18} | {statistics.mean(nd):.1f}")


if __name__ == "__main__":
    main()
