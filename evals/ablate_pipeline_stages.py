"""Pipeline stage ablation: what does each stage of ProofFilter buy?

Compares four configurations on identical candidate sets (1 valid + 9 invalid
tactics per Mathlib state, seeded), answering the reviewer's "what does each
stage contribute?" question with numbers instead of adjectives:

  guard_only    fast_symbolic_filter keep/pass only (no ranking)
  neural_only   cross-encoder sigmoid only, keep top-4 (no guard, no prior)
  lexical_only  rho (goal-token overlap) only, keep top-4 (no guard, no neural)
  full          guard + neural*lexical + gap-conditioned pruning -- the exact
                paper path (evals.kernel_verified_eval.select, mode="ccp_v9_v4")

Metrics per config: valid survival, invalid block rate, and mean latency per
candidate for each stage (guard / encode / neural / lexical), timed on this
machine. The latency row is what the paper's speedup claim divides by -- it
must be measured, not modelled. Neural timing is the torch forward pass
only; encode timing is the DataEncoder whitespace tokenisation; lexical
timing is the rho computation only (an earlier version timed encode inside
the neural number, and rho inside the neural number before that).

Candidate order is shuffled per state with a seed derived from (STAGES_SEED,
state index): Python's sort is stable, so presenting the valid candidate
first would let it win every score tie and inflate the ranking configs.
Shuffling makes tie-breaking random-but-reproducible.

Data: the same Mathlib step pool + corruption generators as
      evals/eval_fast_symbolic_large.py (the 1,008-pair hybrid set family).

Usage:
  PYTORCH_ENABLE_MPS_FALLBACK=1 python -m evals.ablate_pipeline_stages

Env:
  STAGES_N      states to evaluate (default 300)
  STAGES_SEED   sampling seed (default 0)
  STAGES_MODEL  checkpoint (default models/massive_neural_filter_v9_v4.pth;
                the paper's default scorer)

Writes logs/ablate_pipeline_stages.json and prints the comparison table.
"""
import json
import os
import random
import re
import statistics
import time

import torch

from prooffilter.device import get_device
from prooffilter.fast_symbolic_filter import fast_symbolic_filter
from evals.kernel_verified_eval import Scorer as _BaseScorer, select

VOCAB_FILE = "models/universal_vocab.json"
DATA_FILES = [
    "data/mathlib_dataset_combined.json",
    "data/mathlib_dataset_final.json",
    "data/all_theorems_final.json",
    "data/algebra_dataset_clean.json",
]
MODEL_PATH = os.environ.get("STAGES_MODEL", "models/massive_neural_filter_v9_v4.pth")
N = int(os.environ.get("STAGES_N", "300"))
SEED = int(os.environ.get("STAGES_SEED", "0"))
N_INVALID = 9
BEAM_W = 4
OUT_FILE = "logs/ablate_pipeline_stages.json"

device = get_device()
_WORD = re.compile(r"\w+")


class PartsScorer(_BaseScorer):
    """Scorer exposing neural and lexical parts separately.

    score_parts() replicates evals.kernel_verified_eval.Scorer.score exactly
    (colon-split goal, rho = |goal words & cand words| / |cand words|,
    final = sigmoid * (1 + 0.5*rho)) so the `full` config below is the same
    code path the paper's kernel numbers come from. neural_only / lexical_only
    reuse the identical parts, only the decision rule changes.
    """

    def score_parts(self, state, cand):
        ids, seg = self.encoder.encode(state, cand)
        with torch.no_grad():
            s = torch.sigmoid(self.model(ids.to(device), seg.to(device))).item()
        goal = state.split(":")[-1]
        gt = set(_WORD.findall(goal.lower()))
        tc = set(_WORD.findall(cand.lower()))
        rho = len(gt & tc) / len(tc) if tc else 0.0
        return s, rho

    def score_parts_timed(self, state, cand):
        """Same values as score_parts, but times the encoder, the neural
        forward, and the lexical rho separately. (score_parts is kept
        byte-for-byte identical to Scorer.score so the `full` config stays on
        the paper's code path; this variant exists only so the latency row
        is honest.)"""
        t0 = time.perf_counter()
        ids, seg = self.encoder.encode(state, cand)
        t_encode = time.perf_counter() - t0
        t0 = time.perf_counter()
        with torch.no_grad():
            s = torch.sigmoid(self.model(ids.to(device), seg.to(device))).item()
        t_neural = time.perf_counter() - t0
        t0 = time.perf_counter()
        goal = state.split(":")[-1]
        gt = set(_WORD.findall(goal.lower()))
        tc = set(_WORD.findall(cand.lower()))
        rho = len(gt & tc) / len(tc) if tc else 0.0
        t_lexical = time.perf_counter() - t0
        return s, rho, t_encode, t_neural, t_lexical


# --- data: same pool + corruption generators as eval_fast_symbolic_large.py ---

GARBAGE_TEMPLATES = [
    "rw [h_nonexistent_99]", "apply fake_lemma_xyz", "exact h_gone",
    "simp [h_fake]", "left", "constructor", "rw []", "simp ()",
    "rw h_fake at", "exact h$", "rw (hx", "exact " + "a " * 55,
]


def generate_incorrect_tactic(gold_tac, rng):
    if rng.random() < 0.4:
        return rng.choice(GARBAGE_TEMPLATES)
    tokens = gold_tac.replace('[', ' ').replace(']', ' ').split()
    if not tokens:
        return "rw []"
    mutation_type = rng.choice(["duplicate_token", "truncate_at", "insert_junk_math", "mutate_ident"])
    if mutation_type == "duplicate_token":
        idx = rng.randint(0, len(tokens) - 1)
        tokens.insert(idx, tokens[idx])
        return " ".join(tokens)
    elif mutation_type == "truncate_at":
        if "at" in tokens:
            return " ".join(tokens[:tokens.index("at") + 1])
        return gold_tac + " at"
    elif mutation_type == "insert_junk_math":
        idx = rng.randint(0, len(tokens) - 1)
        tokens[idx] += "@#"
        return " ".join(tokens)
    elif mutation_type == "mutate_ident":
        if len(tokens) > 1:
            tokens[1] = "h_" + str(rng.randint(100, 999))
            return " ".join(tokens)
    return "apply fake_lemma"


def load_states(n, seed):
    all_data = []
    for file in DATA_FILES:
        try:
            with open(file) as f:
                data = json.load(f)
            if isinstance(data, list):
                all_data.extend(data)
        except OSError:
            pass
    pairs = []
    for d in all_data:
        stmt, gold = d.get('stmt', ''), d.get('gold', [])
        if not stmt or not gold:
            continue
        tac = gold[0] if isinstance(gold, list) else gold
        if tac:
            pairs.append((stmt, str(tac)))
    pairs = list({p for p in pairs})
    rng = random.Random(seed)
    rng.shuffle(pairs)
    states = []
    for stmt, valid in pairs[:n]:
        invalids = [generate_incorrect_tactic(valid, rng) for _ in range(N_INVALID)]
        states.append((stmt, valid, invalids))
    return states


def main():
    with open(VOCAB_FILE) as f:
        vocab = json.load(f)
    states = load_states(N, SEED)
    print(f"States: N={len(states)} | model={MODEL_PATH} | seed={SEED}")
    scorer = PartsScorer(MODEL_PATH, vocab)
    scorers = {"v9_v4": scorer}

    surv = {c: 0 for c in ("guard_only", "neural_only", "lexical_only", "full")}
    blocked = {c: [] for c in surv}   # per-state invalid block rates
    lat = {"guard": [], "encode": [], "neural": [], "lexical": []}

    for si, (stmt, valid, invalids) in enumerate(states):
        # Per-state shuffle, seeded by (SEED, si): sort() is stable, so a
        # fixed candidate order would hand every score tie to whichever
        # candidate came first (the valid one, if unshuffled) and inflate
        # the ranking configs. Shuffled ties break randomly but reproducibly.
        s_rng = random.Random(SEED * 1_000_003 + si)
        cands = [valid] + invalids
        s_rng.shuffle(cands)

        # --- guard_only ---
        t0 = time.perf_counter()
        kept_g = [c for c in cands if fast_symbolic_filter(stmt, c)[0]]
        lat["guard"].append((time.perf_counter() - t0) / len(cands))
        surv["guard_only"] += valid in kept_g
        blocked["guard_only"].append(sum(c not in kept_g for c in invalids) / N_INVALID)

        # --- neural_only / lexical_only (rank top-4, no guard) ---
        parts = {}
        for c in cands:
            s, rho, t_e, t_n, t_l = scorer.score_parts_timed(stmt, c)
            lat["encode"].append(t_e)
            lat["neural"].append(t_n)
            lat["lexical"].append(t_l)
            parts[c] = (s, rho)

        top4_n = sorted(cands, key=lambda c: parts[c][0], reverse=True)[:BEAM_W]
        top4_l = sorted(cands, key=lambda c: parts[c][1], reverse=True)[:BEAM_W]
        surv["neural_only"] += valid in top4_n
        surv["lexical_only"] += valid in top4_l
        blocked["neural_only"].append(sum(c not in top4_n for c in invalids) / N_INVALID)
        blocked["lexical_only"].append(sum(c not in top4_l for c in invalids) / N_INVALID)

        # --- full: the paper's selection path ---
        sel = select(stmt, cands, "ccp_v9_v4", scorers)
        surv["full"] += valid in sel
        blocked["full"].append(sum(c not in sel for c in invalids) / N_INVALID)

        if (si + 1) % 50 == 0:
            print(f"  ... {si + 1}/{len(states)}", flush=True)

    n = len(states)
    rows = {}
    print(f"\n{'config':<12} | {'valid kept':<10} | {'invalid blocked':<15} | note")
    print("-" * 72)
    notes = {
        "guard_only": "keep = guard pass (no ranking)",
        "neural_only": f"keep = top-{BEAM_W} by neural score",
        "lexical_only": f"keep = top-{BEAM_W} by rho",
        "full": "guard + neural*prior + CCP select",
    }
    for c in surv:
        s_rate = 100 * surv[c] / n
        b_mean = 100 * statistics.mean(blocked[c])
        b_sd = 100 * (statistics.stdev(blocked[c]) if n > 1 else 0.0)
        rows[c] = {"valid_kept_pct": s_rate,
                   "invalid_blocked_mean_pct": b_mean,
                   "invalid_blocked_stdev": b_sd}
        print(f"{c:<12} | {s_rate:6.1f}%    | {b_mean:6.1f}% \u00b1 {b_sd:4.1f}   | {notes[c]}")

    lat_row = {k: {"mean_ms": 1000 * statistics.mean(v), "n": len(v)} for k, v in lat.items()}
    print("\nPer-candidate stage latency (mean over all candidates):")
    for k, v in lat_row.items():
        print(f"  {k:<8} {v['mean_ms']:.3f} ms  (n={v['n']})")

    os.makedirs("logs", exist_ok=True)
    with open(OUT_FILE, "w") as f:
        json.dump({"config": {"model": MODEL_PATH, "n_states": n, "seed": SEED,
                               "n_invalid_per_state": N_INVALID, "beam_w": BEAM_W,
                               "prior": "colon-split s*(1+0.5*rho), same as kernel_verified_eval",
                               "guard": "fast_symbolic_filter incl. sorry/sorryAx reject (2026-09-28)",
                               "candidate_order": "per-state shuffle, seed=SEED*1000003+si; "
                                                  "ties break randomly but reproducibly",
                               "timing": "encode=DataEncoder whitespace tokenisation; "
                                          "neural=torch forward only; lexical=rho only",
                               "full_mode": "ccp_v9_v4 (paper default scorer)"},
                   "stages": rows, "latency_ms_per_candidate": lat_row}, f, indent=2)
    print(f"\nWrote {OUT_FILE}")


if __name__ == "__main__":
    main()
