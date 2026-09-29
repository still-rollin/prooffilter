"""Live-generator audit at scale (GitHub issue #4).

End-to-end: a real generator (GPT-4o by default) proposes K candidate tactics per
theorem -> ProofFilter (symbolic guard + V9-v4 neural scorer + lexical grounding
prior + gap-conditioned CCP) selects <= W -> every selected candidate is
submitted to the real Lean 4 kernel (`lake env lean`, Mathlib pinned).

Unlike the survival harnesses (synthetic noise) and kernel_verified_eval.py
(hand-built 30-candidate pool), the candidate distribution here is whatever the
generator actually emits -- the regime the paper's efficiency claim is about.
Compares baseline (first-W raw), symbolic-only, V5+CCP, V9-v4+CCP, and an oracle
(all K candidates verified: the pool's achievable ceiling).

Deliberately zero-shot generation: no tactic names or answer-space hints in the
prompt, so the model cannot mode-collapse onto our own hand-picked closer list
(the failure observed with a grounded prompt in the Ollama pilot).

Cost: N*K generator calls (default 50*8 = 400; on the order of $1-2 with GPT-4o)
plus kernel batches (~30-60 s per 60-candidate batch). Everything is resumable:
raw candidates and kernel verdicts are cached in logs/live_generator_audit_state.json,
so re-runs never re-pay for generation or re-verify the same tactic.
Candidates are namespaced by generator config (model/K/temperature/prompt/
endpoint): switching models starts a fresh candidate cache instead of silently
reusing another config's outputs, while kernel verdicts are content-addressed
and shared across configs.

By default only the "easy" theorems are audited: the ones where the hand-built
pool's oracle was nonzero in kernel_verified_eval.py (a single tactic provably
can close them). On arbitrary miniF2F theorems even strong generators score ~0
with one tactic, which makes every config read 0% and the audit uninformative.
Disable with LIVE_EASY_ONLY=0.

Candidates are sanitized (markdown fences stripped) before the filter, the same
convention as evals/run_perfect_lean_audit.py: the audit measures tactic
*selection*, not formatting robustness.

Usage:
  export OPENAI_API_KEY=...
  source v2env/bin/activate
  export PYTORCH_ENABLE_MPS_FALLBACK=1   # Apple Silicon
  python -m evals.live_generator_audit
  LIVE_N=25 LIVE_K=12 python -m evals.live_generator_audit   # smaller/cheaper
  # Gemini (or any OpenAI-compatible endpoint):
  export LIVE_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
  LIVE_GEN_MODEL=gemini-2.0-flash python -m evals.live_generator_audit
"""
import hashlib
import json
import os
import re
import sys
import time

import pandas as pd

sys.path.insert(0, ".")
from evals.kernel_verified_eval import (
    CSV_FILE, VOCAB_FILE, BATCH_SIZE, PLAUSIBLE,
    Scorer, run_batch, select,
    load_state as kernel_load_state,
)

import openai

LIVE_STATE_FILE = "logs/live_generator_audit_state.json"
MODEL_V5 = "models/massive_neural_filter.pth"
MODEL_V9_V4 = "models/massive_neural_filter_v9_v4.pth"  # default scorer (README)

N = int(os.environ.get("LIVE_N", "50"))
K = int(os.environ.get("LIVE_K", "8"))
GEN_MODEL = os.environ.get("LIVE_GEN_MODEL", "gpt-4o")
TEMPERATURE = float(os.environ.get("LIVE_TEMPERATURE", "0.7"))
MAX_TOKENS = int(os.environ.get("LIVE_MAX_TOKENS", "120"))
# Any OpenAI-compatible endpoint, e.g. Gemini:
#   https://generativelanguage.googleapis.com/v1beta/openai/
BASE_URL = os.environ.get("LIVE_BASE_URL", "").strip() or None
EASY_ONLY = os.environ.get("LIVE_EASY_ONLY", "1") == "1"
BEAM_W = 4  # matches kernel_verified_eval.select's baked-in budget (paper Table 2)

SYSTEM_PROMPT = (
    "You are a Lean 4 tactic generator. Output ONLY a single Lean 4 tactic "
    "that closes the given goal. No markdown. No explanation."
)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def config_id():
    """Everything that determines what the cached candidates mean.

    Candidates are keyed by (config, theorem): changing the model, K,
    temperature, prompt, or endpoint transparently starts a fresh candidate
    cache instead of silently reusing another config's outputs under the new
    model's name. Kernel verdicts stay content-addressed (LIVE{i}|||{tactic})
    and are safely shared across configs: the same tactic on the same
    statement has the same verdict whatever generated it.
    """
    return {
        "gen_model": GEN_MODEL,
        "k": K,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "base_url": BASE_URL or "default",
        "easy_only": EASY_ONLY,
        "system_prompt": SYSTEM_PROMPT,
    }


def config_key():
    return hashlib.sha1(
        json.dumps(config_id(), sort_keys=True).encode()).hexdigest()[:12]


def cand_key(cfg_key, i):
    return f"{cfg_key}|||{i}"


def load_live_state():
    if os.path.exists(LIVE_STATE_FILE):
        with open(LIVE_STATE_FILE) as f:
            return json.load(f)
    return {"candidates": {}, "verdicts": {}}


def save_live_state(state):
    os.makedirs("logs", exist_ok=True)
    with open(LIVE_STATE_FILE, "w") as f:
        json.dump(state, f)


def sanitize_candidate(text):
    """Strip markdown fences real generators wrap around tactics.

    Without this, a correct proof inside ```lean fences would be rejected by
    the symbolic guard purely for formatting. Every config sees the sanitized
    text, so the comparison stays fair.
    """
    text = re.sub(r"```(\w+)?(?=\n)", "", text)  # opening fence + tag, e.g. ```lean
    text = text.replace("```", "")  # any remaining fences (closing, inline)
    return text.strip().strip(";").strip()


def extract_tactic(text):
    """Pull the tactic body out of a full-theorem wrapper.

    Generators sometimes ignore the "single tactic" instruction and return a
    complete declaration (``theorem foo : T := by tac``). The kernel harness
    splices the candidate into ``example <stmt> := by <candidate>``, so a
    wrapped declaration would fail for purely syntactic reasons and pollute
    the selection measurement. If a ``:= by`` block is present we score and
    verify its body; otherwise the text is returned unchanged (and whatever
    the generator emitted is fairly measured, wrapper or not).
    """
    t = text.strip()
    # "Tactic: simp" echoes of the prompt's trailing cue.
    t = re.sub(r"^(tactic\s*:\s*)", "", t, flags=re.IGNORECASE)
    parts = re.split(r":=\s*by\b", t, flags=re.IGNORECASE)
    if len(parts) > 1:
        t = parts[-1].strip()
    return t.strip().strip(";").strip()


def easy_theorem_indices(n_statements, kernel_verdicts):
    """Indices where the hand-built pool's oracle was nonzero: at least one of
    the plausible single-tactic closers kernel-verified on that statement.
    These are the theorems a live generator has a realistic chance of closing
    with one tactic (68/241 = 28.2% in the paper's Table 2).
    """
    return [i for i in range(n_statements)
            if any(kernel_verdicts.get(f"{i}|||{p}", False) for p in PLAUSIBLE)]


def generate_candidates(client, stmt, idx):
    """K raw tactic samples from the generator. Failures yield fewer, not a crash."""
    cands = []
    use_seed = True
    for k in range(K):
        kwargs = dict(
            model=GEN_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Goal: {stmt}\nTactic:"},
            ],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
        )
        if use_seed:
            kwargs["seed"] = 1000 * idx + k
        try:
            resp = client.chat.completions.create(**kwargs)
        except Exception as e:
            # Some OpenAI-compatible endpoints (e.g. Gemini) reject `seed`.
            if use_seed and "seed" in str(e).lower():
                use_seed = False
                kwargs.pop("seed", None)
                log("    [gen] endpoint rejects `seed`; continuing without it")
                try:
                    resp = client.chat.completions.create(**kwargs)
                except Exception as e2:
                    log(f"    [gen] k={k} failed: {e2}")
                    time.sleep(1)
                    continue
            else:
                log(f"    [gen] k={k} failed: {e}")
                time.sleep(1)
                continue
        text = extract_tactic(sanitize_candidate(resp.choices[0].message.content.strip()))
        if text:
            cands.append(text)
    # Dedupe, preserve order (a generator repeating itself is itself a signal).
    return list(dict.fromkeys(cands))


def main():
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is not set -- cannot run the live-generator audit.")
    client = openai.OpenAI(api_key=api_key, base_url=BASE_URL)

    log(f"Live-generator audit: N={N} theorems x K={K} samples "
        f"({N * K} generator calls, model={GEN_MODEL}, T={TEMPERATURE}, "
        f"endpoint={'default' if not BASE_URL else BASE_URL}, easy_only={EASY_ONLY})")

    log("Loading vocab + scorers (V5, V9-v4)...")
    with open(VOCAB_FILE) as f:
        vocab = json.load(f)
    scorers = {
        "v5": Scorer(MODEL_V5, vocab),
        "v9": Scorer(MODEL_V9_V4, vocab),
    }

    df = pd.read_csv(CSV_FILE)
    statements = [str(s).strip() for s in df["Full_Statement"]]
    # Reuse the statement-validation verdicts from the kernel harness instead of
    # re-running `sorry` validation: a statement is usable iff it compiled there.
    kernel_verdicts = kernel_load_state()["verdicts"]
    override = os.environ.get("LIVE_INDICES")
    if override:
        valid_idx = [int(x) for x in override.split(",")]
    else:
        valid_idx = [i for i in range(len(statements))
                     if kernel_verdicts.get(f"VAL{i}", False)]
        if EASY_ONLY:
            easy = easy_theorem_indices(len(statements), kernel_verdicts)
            if easy:
                easy_set = set(easy)
                valid_idx = [i for i in valid_idx if i in easy_set]
                log(f"[theorems] easy-only: {len(valid_idx)} single-tactic-closable statements")
            else:
                log("[theorems] WARNING: no easy-subset verdicts in kernel cache; "
                    "auditing all validated statements (expect ~0 signal)")
        valid_idx = valid_idx[:N]
    log(f"Auditing {len(valid_idx)} validated statements: {valid_idx[:10]}" +
        ("..." if len(valid_idx) > 10 else ""))

    state = load_live_state()
    cfg_key = config_key()
    history = state.setdefault("config_history", {})
    if cfg_key not in history:
        history[cfg_key] = config_id()
        log(f"[cache] new generator config ({cfg_key}); candidates cached "
            f"separately from {len(history) - 1} earlier config(s)")
    else:
        log(f"[cache] resuming generator config {cfg_key} "
            f"({history[cfg_key]['gen_model']}, K={history[cfg_key]['k']})")
    cached_cands, verdicts = state["candidates"], state["verdicts"]

    # Phase 1: generation (cached per config; never re-pays).
    for i in valid_idx:
        key = cand_key(cfg_key, i)
        if key in cached_cands:
            log(f"[gen] theorem {i}: {len(cached_cands[key])} candidates (cached)")
            continue
        log(f"[gen] theorem {i}: sampling {K} candidates from {GEN_MODEL}...")
        cands = generate_candidates(client, statements[i], i)
        cached_cands[key] = cands
        save_live_state(state)
        log(f"[gen] theorem {i}: {len(cands)} unique candidates")
        time.sleep(1)  # be polite to the API

    # Phase 2: selection per config (cheap, local).
    configs = ["baseline", "symbolic_only", "ccp_v5", "ccp_v9"]
    selections = {}
    for mode in configs:
        selections[mode] = {}
        for i in valid_idx:
            cands = cached_cands[cand_key(cfg_key, i)]
            selections[mode][i] = select(statements[i], cands, mode, scorers)
        avg = sum(len(v) for v in selections[mode].values()) / max(len(valid_idx), 1)
        log(f"[select] {mode}: avg {avg:.2f} kernel calls/theorem")

    # Phase 3: kernel-verify the union of selections + all candidates (oracle).
    # Verdict keys are content-addressed, so verdicts are shared across configs.
    todo = []
    seen = set()
    for i in valid_idx:
        pool = set(cached_cands[cand_key(cfg_key, i)])
        for mode in configs:
            pool |= set(selections[mode][i])
        for tac in pool:
            key = f"LIVE{i}|||{tac}"
            if key not in verdicts and key not in seen:
                seen.add(key)
                todo.append((key, statements[i], tac))
    log(f"[kernel] {len(todo)} unique attempts to verify "
        f"({-(-len(todo) // BATCH_SIZE)} batches)")
    for b in range(0, len(todo), BATCH_SIZE):
        chunk = todo[b:b + BATCH_SIZE]
        log(f"[kernel] batch {b // BATCH_SIZE + 1}/{-(-len(todo) // BATCH_SIZE)}")
        verdicts.update(run_batch(chunk))
        save_live_state(state)

    # Phase 4: report.
    n = len(valid_idx)
    print("\n" + "=" * 78)
    print(f"LIVE-GENERATOR AUDIT ({GEN_MODEL}, N={n} statements, K={K}/theorem, W={BEAM_W})")
    print("=" * 78)
    print(f"{'config':<14} | {'solved':<8} | {'solve rate':<10} | "
          f"{'calls/thm':<10} | solves/100 calls")
    for mode in configs + ["oracle"]:
        if mode == "oracle":
            solved = sum(1 for i in valid_idx
                         if any(verdicts.get(f"LIVE{i}|||{c}", False)
                                for c in cached_cands[cand_key(cfg_key, i)]))
            calls = sum(len(cached_cands[cand_key(cfg_key, i)]) for i in valid_idx)
        else:
            solved = sum(1 for i in valid_idx
                         if any(verdicts.get(f"LIVE{i}|||{t}", False)
                                for t in selections[mode][i]))
            calls = sum(len(selections[mode][i]) for i in valid_idx)
        sr = 100 * solved / n if n else 0
        cpt = calls / n if n else 0
        eff = 100 * solved / calls if calls else 0
        print(f"{mode:<14} | {solved:<8} | {sr:6.1f}%    | {cpt:6.2f}    | {eff:6.1f}")
    save_live_state(state)
    log("DONE -- raw candidates + verdicts cached in " + LIVE_STATE_FILE)


if __name__ == "__main__":
    main()
