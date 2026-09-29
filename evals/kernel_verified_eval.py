"""Kernel-in-the-loop evaluation on all 244 miniF2F statements (GitHub issue #2).

Unlike the GT-survival experiments, every selected candidate here is submitted to
the real Lean 4 kernel (`lake env lean` in envs/algebra_subset, Mathlib pinned):
a theorem counts as SOLVED only if a selected tactic closes the goal.

Protocol per theorem (seeded):
  - 30 candidates: 8 plausible closers (nlinarith, norm_num, ...) + 22 noise
    (hallucinated lemmas, malformed syntax, markdown fences, junk).
  - Config selects <= W=4 candidates; each selected candidate = 1 kernel call.
  - Configs: baseline (first-4), symbolic_only, ccp_v5, ccp_v9, ccp_v9_v4.

Efficiency: attempts are deduplicated globally and verified in batches of ~60
`example` declarations per .lean file (Mathlib imports once per batch, ~30 s).
Lean 4's parser recovers at each `example`, so pass/fail is attributed by line
(verified: malformed candidates do not cascade into later lines).

Usage:  PYTORCH_ENABLE_MPS_FALLBACK=1 python -m evals.kernel_verified_eval
Progress/results are appended to logs/kernel_eval_state.json (resumable).

Encoder regime: every released checkpoint was trained/evaluated with the
historical v1 encoder (hard right-truncate; tactic truncated first on long
states). Scorers default to that regime (PF_ENCODER_LEGACY=1) so the paper's
figures reproduce verbatim; set PF_ENCODER_LEGACY=0 for the fixed
tactic-reserving encoder (see prooffilter/lightweight_dual_encoder.py).
"""
import json
import os
import random
import re
import subprocess

import pandas as pd
import torch

from prooffilter.device import get_device
from prooffilter.fast_symbolic_filter import fast_symbolic_filter
from prooffilter.lightweight_dual_encoder import LightweightFilterTransformer, DataEncoder

CSV_FILE = "data/lean_theorems_output (2).csv"
VOCAB_FILE = "models/universal_vocab.json"
MODELS = {"v5": "models/massive_neural_filter.pth", "v9": "models/massive_neural_filter_v9_elite.pth",
          "v9_v4": "models/massive_neural_filter_v9_v4.pth",
          "v9_v5": "models/massive_neural_filter_v9_v5.pth"}
LEAN_PROJECT = "envs/algebra_subset"
STATE_FILE = "logs/kernel_eval_state.json"
SEED = 42
BEAM_W = 4
BATCH_SIZE = 60
BATCH_TIMEOUT = 900

device = get_device()

PLAUSIBLE = ["nlinarith", "norm_num", "ring_nf", "omega", "linarith", "simp", "positivity", "aesop"]
NOISE = [
    "apply fake_lemma_xyz", "rw [h_nonexistent_99]", "exact h_gone", "simp [h_fake]",
    "rw [foo]]", "rw []", "simp simp simp", "```lean", "Next step should be: rw [h]",
    "exact h$", "rw (hx", "left", "constructor", "exact " + "a " * 55,
] + [f"junk_tactic_{i}" for i in range(8)]


class Scorer:
    def __init__(self, model_path, vocab, legacy_truncation=None):
        # legacy_truncation=None -> DataEncoder reads PF_ENCODER_LEGACY
        # (default "1"): the historical v1 encoder the paper's numbers were
        # produced with. Pass False / PF_ENCODER_LEGACY=0 for the fixed
        # tactic-reserving encoder.
        self.encoder = DataEncoder(vocab, legacy_truncation=legacy_truncation)
        self.model = LightweightFilterTransformer(len(vocab)).to(device)
        self.model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        self.model.eval()

    def score(self, state, cand):
        ids, seg = self.encoder.encode(state, cand)
        with torch.no_grad():
            s = torch.sigmoid(self.model(ids.to(device), seg.to(device))).item()
        goal = state.split(":")[-1]
        gt = set(re.findall(r"\w+", goal.lower()))
        tc = set(re.findall(r"\w+", cand.lower()))
        rho = len(gt & tc) / len(tc) if tc else 0
        return s * (1 + 0.5 * rho)


def make_candidates(rng):
    cands = PLAUSIBLE + NOISE + [f"junk_tactic_{rng.randint(100, 999)}" for _ in range(30 - len(PLAUSIBLE) - len(NOISE))]
    cands = cands[:30]
    rng.shuffle(cands)
    return cands


# Gap-Conditioned Pruning: interpolate between the old exploration/exploitation
# bounds using the NORMALIZED score gap between rank-1 and rank-2, rather than
# a hard cutoff on the raw top score. A large gap (clear winner) pushes tau
# toward TAU_HIGH (tight); a small gap (bunched, unreliable ranking) pushes it
# toward TAU_LOW (wide). GAP_SCALE=0.3 is the gap above which we treat the
# ranking as fully confident (matches the ~0.3-0.8 gaps seen between ground
# truth and noise in the V5 scoring diagnostics of Sec. 3.7).
TAU_LOW, TAU_HIGH, GAP_SCALE = 0.10, 0.35, 0.3


# Explicit config -> checkpoint mapping. The old ternary silently routed ANY
# non-ccp_v5 mode to v9 -- a new config added without updating the dispatch
# would have been scored by the wrong checkpoint with no error. Fail loud.
_SCORER_MODEL_FOR_MODE = {"ccp_v5": "v5", "ccp_v9": "v9", "ccp_v9_v4": "v9_v4", "ccp_v9_v5": "v9_v5"}


def select(stmt, cands, mode, scorers):
    if mode == "baseline":
        return cands[:BEAM_W]
    passed = [c for c in cands if fast_symbolic_filter(stmt, c)[0]]
    if mode == "symbolic_only":
        return passed[:BEAM_W]
    scorer = scorers[_SCORER_MODEL_FOR_MODE[mode]]
    scored = sorted(((c, scorer.score(stmt, c)) for c in passed), key=lambda x: x[1], reverse=True)
    if not scored:
        return []
    gap = scored[0][1] - (scored[1][1] if len(scored) > 1 else scored[0][1])
    tau = TAU_LOW + (TAU_HIGH - TAU_LOW) * min(gap / GAP_SCALE, 1.0)
    # NOTE (rank-safety): the trailing [:BEAM_W] caps selection at the beam
    # budget, so the `s > tau` widening clause cannot take effect at this width
    # by design -- the top-W already saturate the kernel budget, making CCP a
    # no-op here (same documented no-op as in evals/prover_loop_seeded.py).
    # tau is therefore computed but unused; it is kept to document the intended
    # widening semantics for harnesses that permit more than W selections.
    return [c for i, (c, s) in enumerate(scored) if i < BEAM_W or s > tau][:BEAM_W]


def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE) as f:
            return json.load(f)
    return {"verdicts": {}}  # key "idx|||tactic" -> true/false


def save_state(state):
    os.makedirs("logs", exist_ok=True)
    with open(STATE_FILE, "w") as f:
        json.dump(state, f)


def run_batch(attempts, sorry_is_failure=True):
    """attempts: list of (key, statement, tactic). Returns {key: bool}.

    `sorry` is a WARNING, not an error (exit code 0, no "error" token) --
    a candidate that bails out with `sorry` on an unproved (or even false)
    goal must not be counted as solving it. Real generators use `sorry`
    routinely as an honest "I couldn't finish this" marker; without this,
    every such candidate would be silently credited as a solve.

    `sorry_is_failure=False` is for statement *validation* (Phase 0): there a
    bare `sorry` is the probe, and a statement is valid iff it raises no
    *error* -- the sorry-warning itself is expected and must not invalidate
    the statement."""
    lines = ["import Mathlib", ""]
    line_of = {}
    for key, stmt, tac in attempts:
        # `by` goes on its own line and the tactic starts on the line after.
        # Putting `tac`'s first line inline after `by example {stmt} := by `
        # is wrong for multi-line candidates: Lean 4's tactic blocks are
        # indentation-sensitive relative to the column of the first tactic
        # token, and that column would then depend on the (variable) length
        # of `stmt`, silently breaking every continuation line's alignment.
        # Putting `by` at the end of its own line makes the first tactic line
        # (wherever it starts) the reference column, matching how the
        # candidate was originally indented -- EXCEPT real generator output
        # (e.g. DeepSeek-Prover-V2's released proofs) sometimes has a final
        # line at column 0 (e.g. a trailing `exact h`) while the rest of the
        # block sits at column 2+. Lean's tactic block ends at the first line
        # indented less than the block's reference column, so that line
        # silently falls OUTSIDE the block -- "unexpected identifier; expected
        # command", goal reported unsolved, and it looks like the proof is
        # wrong when it's actually a formatting artifact.
        # (A uniform shift of every line does NOT fix this: the reference
        # column shifts by the same amount as the anomalous line, so the
        # gap -- and the bug -- survives. Instead, bump only lines that sit
        # LESS indented than the block's own first line up to match it;
        # lines already >= that stay untouched, preserving real nesting.)
        tac_lines = tac.split("\n")
        first_indent = len(tac_lines[0]) - len(tac_lines[0].lstrip(" ")) if tac_lines else 0
        fixed_lines = []
        for ln in tac_lines:
            cur = len(ln) - len(ln.lstrip(" "))
            fixed_lines.append(" " * (first_indent - cur) + ln if ln.strip() and cur < first_indent else ln)
        entry = f"example {stmt} := by\n" + "\n".join(fixed_lines)
        # A candidate's own tactic text can itself contain newlines (real LLM
        # output frequently does, e.g. multi-line `have` blocks). If we only
        # record the entry's FIRST line, every later candidate's line number
        # silently shifts by however many extra lines this one added, and
        # Lean's error attribution for all subsequent entries in the batch
        # becomes wrong. Track every physical line this entry occupies.
        entry_lines = entry.split("\n")
        start = len(lines) + 1
        for offset in range(len(entry_lines)):
            line_of[start + offset] = key
        lines.extend(entry_lines)
    path = os.path.join(LEAN_PROJECT, "kernel_batch.lean")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    try:
        r = subprocess.run(["lake", "env", "lean", "kernel_batch.lean"],
                           cwd=LEAN_PROJECT, capture_output=True, text=True, timeout=BATCH_TIMEOUT)
        out = r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return {key: False for key, _, _ in attempts}  # conservative: timeout batch = all fail
    finally:
        if os.path.exists(path):
            os.remove(path)
    # `sorry` is a WARNING, not an error (exit code 0, no "error" token) --
    # a candidate that bails out with `sorry` on an unproved (or even false)
    # goal must not be counted as solving it. Real generators use `sorry`
    # routinely as an honest "I couldn't finish this" marker; without this,
    # every such candidate would be silently credited as a solve.
    failed_lines = {
        int(m) for m in re.findall(r"kernel_batch\.lean:(\d+):\d+: error", out)
    }
    sorry_lines = {
        int(m) for m in re.findall(
            r"kernel_batch\.lean:(\d+):\d+: warning: declaration uses 'sorry'", out)
    }
    # A candidate spans one or more physical lines; it fails if an error (or
    # a sorry-warning, unless this is a validation probe) was reported on ANY
    # of them.
    failed_keys = {line_of[ln] for ln in failed_lines if ln in line_of}
    sorry_keys = {line_of[ln] for ln in sorry_lines if ln in line_of}
    bad_keys = failed_keys | (sorry_keys if sorry_is_failure else set())
    return {key: (key not in bad_keys) for key, _, _ in attempts}


def main():
    with open(VOCAB_FILE) as f:
        vocab = json.load(f)
    scorers = {v: Scorer(p, vocab) for v, p in MODELS.items()}
    df = pd.read_csv(CSV_FILE)
    statements = [str(s).strip() for s in df["Full_Statement"]]
    print(f"Loaded {len(statements)} miniF2F statements")

    # Phase 0: validate statements compile with `sorry` (exclude broken ones).
    # NOTE: validation passes sorry_is_failure=False -- the sorry *warning* is
    # the expected outcome of the probe; only a real *error* invalidates.
    state = load_state()
    verdicts = state["verdicts"]
    val_attempts = [(f"VAL{i}", s, "sorry") for i, s in enumerate(statements) if f"VAL{i}" not in verdicts]
    for i in range(0, len(val_attempts), BATCH_SIZE):
        chunk = val_attempts[i:i + BATCH_SIZE]
        print(f"[validate] batch {i // BATCH_SIZE + 1}/{-(-len(val_attempts) // BATCH_SIZE)}")
        verdicts.update({k: v for k, v in run_batch(chunk, sorry_is_failure=False).items()})
        save_state(state)
    # `sorry` emits a warning, not an error; a statement is valid if no *error* line.
    valid_idx = [i for i in range(len(statements)) if verdicts.get(f"VAL{i}", False)]
    print(f"Valid statements: {len(valid_idx)}/{len(statements)}")

    # Phase 1: selection (cheap, local) for all configs
    configs = ["baseline", "symbolic_only", "ccp_v5", "ccp_v9"]
    selections = {}
    rng_master = random.Random(SEED)
    cand_sets = {i: make_candidates(random.Random(SEED * 1000 + i)) for i in valid_idx}
    for mode in configs:
        selections[mode] = {i: select(statements[i], cand_sets[i], mode, scorers) for i in valid_idx}
        print(f"[select] {mode}: avg {sum(len(v) for v in selections[mode].values()) / len(valid_idx):.1f} kernel calls/thm")

    # Phase 2: kernel-verify the union of all selected attempts (deduplicated)
    todo = []
    seen = set()
    for mode in configs:
        for i in valid_idx:
            for tac in selections[mode][i]:
                key = f"{i}|||{tac}"
                if key not in verdicts and key not in seen:
                    seen.add(key)
                    todo.append((key, statements[i], tac))
    print(f"[kernel] {len(todo)} unique attempts to verify")
    for b in range(0, len(todo), BATCH_SIZE):
        chunk = todo[b:b + BATCH_SIZE]
        print(f"[kernel] batch {b // BATCH_SIZE + 1}/{-(-len(todo) // BATCH_SIZE)}")
        verdicts.update(run_batch(chunk))
        save_state(state)

    # Phase 3: report
    print("\n" + "=" * 74)
    print(f"KERNEL-VERIFIED RESULTS (N={len(valid_idx)} miniF2F statements, W={BEAM_W}, seed={SEED})")
    print("=" * 74)
    print(f"{'config':<14} | {'solve rate':<11} | {'kernel calls/thm':<17} | solves per 100 calls")
    for mode in configs:
        solved = sum(
            1 for i in valid_idx
            if any(verdicts.get(f"{i}|||{t}", False) for t in selections[mode][i])
        )
        calls = sum(len(selections[mode][i]) for i in valid_idx)
        sr = 100 * solved / len(valid_idx)
        cpt = calls / len(valid_idx)
        eff = 100 * solved / calls if calls else 0
        print(f"{mode:<14} | {sr:6.1f}%     | {cpt:6.2f}            | {eff:6.1f}")
    save_state(state)


if __name__ == "__main__":
    main()
