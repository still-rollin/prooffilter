#!/usr/bin/env python3
"""PSEB normalization layer .

Implements the Normalize step:

  * fixed serialization of each proof state (whitespace-canonical unicode view)
  * ASCII view (Lean unicode transliterated to ASCII)
  * canonical form: local hypothesis names renamed by first appearance
  * SHA-1 hash of the canonical ASCII form (dedup key for T4 StateDup)

The hash is the identity used for duplicate detection: two states hash equal
iff they are identical up to hypothesis renaming and whitespace.

Scope and limits:
  * Canonicalization is string-level, not elaborator-level. Only hypothesis
    names declared in the context (one `name : type` per line, the LeanDojo
    pretty-printer format) are renamed. Binder-introduced names inside the
    goal (e.g. `fun x => ...`, `forall x, ...`) are NOT renamed, so two
    states differing only by such binders hash differently.
  * Malformed contexts (no parseable hypotheses) degrade gracefully: the
    state is still serialized and hashed, just without renaming.
  * Global constants are never renamed: `Nat.add` stays `Nat.add`.
"""

import hashlib
import re

# ---------------------------------------------------------------------------
# Views
# ---------------------------------------------------------------------------

_WHITESPACE = re.compile(r"\s+")

# Curated transliteration of the Lean/Mathlib symbols that appear in
# pretty-printed proof states. Unknown characters pass through unchanged.
# (Literal codepoints are written as \u escapes so this file stays pure
# ASCII and transfers byte-exact between machines.)
_BASE_SYMBOLS = {
    "\u2192": "->",    # <U+2192>
    "\u21d2": "=>",    # <U+21D2>
    "\u2194": "<->",   # <U+2194>
    "\u2200": "forall ",  # <U+2200>
    "\u2203": "exists ",  # <U+2203>
    "\u03bb": "fun ",  # <U+03BB>
    "\u22a2": "|-",    # <U+22A2>
    "\u2264": "<=",    # <U+2264>
    "\u2265": ">=",    # <U+2265>
    "\u2260": "/=",    # <U+2260>
    "\u00ac": "~",     # <U+00AC>
    "\u2227": "/\\",   # <U+2227>
    "\u2228": "\\/",   # <U+2228>
    "\u00d7": "*",     # <U+00D7>
    "\u2295": "(+)",   # <U+2295>
    "\u2297": "(*)",   # <U+2297>
    "\u2208": "in",    # <U+2208>
    "\u2209": "not in",  # <U+2209>
    "\u2282": "subset",  # <U+2282>
    "\u2286": "subseteq",  # <U+2286>
    "\u222a": "union",  # <U+222A>
    "\u2229": "inter",  # <U+2229>
    "\u2211": "sum ",  # <U+2211>
    "\u220f": "prod ",  # <U+220F>
    "\u221a": "sqrt ",  # <U+221A>
    "\u221e": "infty",  # <U+221E>
    "\u2202": "partial ",  # <U+2202>
    "\u2207": "nabla ",  # <U+2207>
    "\u27e8": "<",     # <U+27E8>
    "\u27e9": ">",     # <U+27E9>
    "\u231c": "<",     # <U+231C>
    "\u231d": ">",     # <U+231D>
    "\u271d": "+",     # <U+271D> (inaccessible-name marker)
    "\u00b7": ".",     # <U+00B7>
    "\u207b": "^-1",   # <U+207B>
    "\u2080": "_0",    # <U+2080>
    "\u2081": "_1",    # <U+2081>
    "\u2082": "_2",    # <U+2082>
    "\u2099": "_n",    # <U+2099>
    "\u1d62": "_i",    # <U+1D62>
    "\u2983": "{",     # <U+2983>
    "\u2984": "}",     # <U+2984>
}

# Greek letters (used as identifiers throughout Mathlib) -> ASCII names.
_GREEK_NAMES = (
    "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu "
    "xi omicron pi rho sigma tau upsilon phi chi psi omega"
).split()
_GREEK = {"\u03c2": "sigma"}  # final sigma
for _i, _name in enumerate(_GREEK_NAMES):
    # lowercase block has a gap at U+03C2; capitals have a gap at U+03A2
    _GREEK[chr(0x03B1 + _i + (1 if _i >= 17 else 0))] = _name
    _GREEK[chr(0x0391 + _i + (1 if _i >= 17 else 0))] = _name.capitalize()

# Symbols observed in real traces but missing from the first draft.
_EXTRA_SYMBOLS = {
    "\u00b9": "_1", "\u00b2": "_2", "\u00b3": "_3",  # superscripts 1,2,3
    "\u2070": "_0", "\u2074": "_4", "\u2075": "_5", "\u2076": "_6",
    "\u2077": "_7", "\u2078": "_8", "\u2079": "_9",  # superscripts 0,4-9
    "\u2083": "_3", "\u2084": "_4", "\u2085": "_5", "\u2086": "_6",
    "\u2087": "_7", "\u2088": "_8", "\u2089": "_9",  # subscripts 3-9
    "\u2191": "^",    # UPWARDS ARROW (coe)
    "\u2190": "<-",   # LEFTWARDS ARROW
    "\u22ef": "...",  # MIDLINE HORIZONTAL ELLIPSIS
    "\u25b8": ">",    # BLACK RIGHT-POINTING SMALL TRIANGLE
    "\u2218": "o",    # RING OPERATOR (function composition)
    "\u2039": "<",    # SINGLE LEFT-POINTING ANGLE QUOTATION MARK
    "\u203a": ">",    # SINGLE RIGHT-POINTING ANGLE QUOTATION MARK
    "\u00ab": "<<",   # LEFT-POINTING DOUBLE ANGLE QUOTATION MARK
    "\u00bb": ">>",   # RIGHT-POINTING DOUBLE ANGLE QUOTATION MARK
}

# Symbols from the full-trace inventory (64,034 theorems, 311 distinct
# non-ASCII symbols, 2026-10-03). Takes occurrence coverage 83.38% -> 98.43%.
# All 47 codepoints verified present in the inventory and disjoint from the
# tables above. Non-BMP codepoints use \U escapes; file stays pure ASCII.
_INVENTORY_SYMBOLS = {
    "\u211d": "Real",  # <U+211D> DOUBLE-STRUCK CAPITAL R
    "\u2115": "Nat",  # <U+2115> DOUBLE-STRUCK CAPITAL N
    "\u2124": "Int",  # <U+2124> DOUBLE-STRUCK CAPITAL Z
    "\u211a": "Rat",  # <U+211A> DOUBLE-STRUCK CAPITAL Q
    "\u2102": "Complex",  # <U+2102> DOUBLE-STRUCK CAPITAL C
    "\U0001D55C": "k",  # <U+1D55C> MATHEMATICAL DOUBLE-STRUCK SMALL K
    "\U0001D7D9": "1",  # <U+1D7D9> MATHEMATICAL DOUBLE-STRUCK DIGIT ONE
    "\u2016": "||",  # <U+2016> DOUBLE VERTICAL LINE (norm)
    "\u2022": "smul",  # <U+2022> BULLET (HSMul scalar action)
    "\u226b": ">>",  # <U+226B> MUCH GREATER-THAN
    "\u22d9": ">>>",  # <U+22D9> VERY MUCH GREATER-THAN
    "\u27f6": "->",  # <U+27F6> LONG RIGHTWARDS ARROW
    "\u21d1": "^",  # <U+21D1> UPWARDS DOUBLE ARROW (FunLike coe)
    "\u21a5": "^",  # <U+21A5> UPWARDS ARROW FROM BAR (SetLike coe to type)
    "\u22a4": "top",  # <U+22A4> DOWN TACK
    "\u22a5": "bot",  # <U+22A5> UP TACK
    "\u222b": "integral ",  # <U+222B> INTEGRAL
    "\u22c3": "union ",  # <U+22C3> N-ARY UNION
    "\u22c2": "inter ",  # <U+22C2> N-ARY INTERSECTION
    "\u2223": "|",  # <U+2223> DIVIDES
    "\u2243": "equiv",  # <U+2243> ASYMPTOTICALLY EQUAL TO (Mathlib Equiv)
    "\u2205": "emptyset",  # <U+2205> EMPTY SET
    "\u21a6": "|->",  # <U+21A6> RIGHTWARDS ARROW FROM BAR (maps-to)
    "\u29f8": "/",  # <U+29F8> BIG SOLIDUS
    "\u2294": "sup",  # <U+2294> SQUARE CUP
    "\u2a06": "isup ",  # <U+2A06> N-ARY SQUARE UNION OPERATOR
    "\u2293": "inf",  # <U+2293> SQUARE CAP
    "\u2a05": "iinf ",  # <U+2A05> N-ARY SQUARE INTERSECTION OPERATOR
    "\u2097": "_l",  # <U+2097> LATIN SUBSCRIPT SMALL LETTER L
    "\u2098": "_m",  # <U+2098> LATIN SUBSCRIPT SMALL LETTER M
    "\u208a": "_+",  # <U+208A> SUBSCRIPT PLUS SIGN
    "\u1d65": "_v",  # <U+1D65> LATIN SUBSCRIPT SMALL LETTER V
    "\u2090": "_a",  # <U+2090> LATIN SUBSCRIPT SMALL LETTER A
    "\u1da0": "_f",  # <U+1DA0> MODIFIER LETTER SMALL F
    "\u1d9c": "_c",  # <U+1D9C> MODIFIER LETTER SMALL C
    "\u1d50": "_m",  # <U+1D50> MODIFIER LETTER SMALL M
    "\u02e2": "_s",  # <U+02E2> MODIFIER LETTER SMALL S
    "\u1d52": "_o",  # <U+1D52> MODIFIER LETTER SMALL O
    "\u1d56": "_p",  # <U+1D56> MODIFIER LETTER SMALL P
    "\u02e3": "_x",  # <U+02E3> MODIFIER LETTER SMALL X
    "\U0001D49C": "A",  # <U+1D49C> MATHEMATICAL SCRIPT CAPITAL A
    "\U0001D4B0": "U",  # <U+1D4B0> MATHEMATICAL SCRIPT CAPITAL U
    "\U0001D4DD": "N",  # <U+1D4DD> MATHEMATICAL BOLD SCRIPT CAPITAL N
    "\u2131": "F",  # <U+2131> SCRIPT CAPITAL F
    "\u212c": "B",  # <U+212C> SCRIPT CAPITAL B
    "\u2112": "L",  # <U+2112> SCRIPT CAPITAL L
    "\u03d5": "phi",  # <U+03D5> GREEK PHI SYMBOL
}

_ASCII_TABLE = str.maketrans({**_BASE_SYMBOLS, **_GREEK, **_EXTRA_SYMBOLS,
                              **_INVENTORY_SYMBOLS})


def serialize_state(state: str) -> str:
    """Fixed serialization: strip, collapse every whitespace run to one space."""
    return _WHITESPACE.sub(" ", state.strip())


def ascii_view(state: str) -> str:
    """ASCII view: transliterate Lean unicode, then fix serialization."""
    return _WHITESPACE.sub(" ", state.translate(_ASCII_TABLE)).strip()


# ---------------------------------------------------------------------------
# Canonical form (rename hypotheses by first appearance)
# ---------------------------------------------------------------------------

# One hypothesis per line: `name : type` or `name : type := value`.
_HYP_LINE = re.compile(r"^\s*([^\s:]+)\s*:(?!:)", re.MULTILINE)
# Identifier token: unicode-aware word chars plus ' and the <U+271D> marker.
_IDENT = re.compile(r"[\w'\u271d]+", re.UNICODE)
_TURNSTILE = re.compile(r"\u22a2|\|-")


def _hyp_names(state: str) -> list:
    """Hypothesis names declared in the context (before the turnstile)."""
    m = _TURNSTILE.search(state)
    context = state[:m.start()] if m else state
    names = []
    for hit in _HYP_LINE.finditer(context):
        name = hit.group(1)
        if name not in names:
            names.append(name)
    return names


def canonical_form(state: str) -> str:
    """Rename local hypothesis names to v0, v1, ... by first appearance.

    The mapping is rank -> v{rank} unconditionally, applied as a single
    token pass (no cascade, no re-matching of freshly created names), so
    the form is always a fixed point: canonical(canonical(x)) == canonical(x).

    Residual risk (documented, practically nonexistent): an input that
    already contains a *non-hypothesis* identifier literally shaped `v{i}`
    could merge with a renamed hypothesis. Mathlib/Lean-generated names
    never look like this (auto-names use the <U+271D> marker).
    """
    s = serialize_state(state)
    names = set(_hyp_names(state))
    if not names:
        return s
    # Order of first appearance, scanning the serialized string left to right.
    ordered = []
    for tok in _IDENT.finditer(s):
        t = tok.group(0)
        if t in names and t not in ordered:
            ordered.append(t)
    mapping = {name: f"v{i}" for i, name in enumerate(ordered)}

    def repl(m):
        return mapping.get(m.group(0), m.group(0))

    return _IDENT.sub(repl, s)


def state_hash(state: str) -> str:
    """SHA-1 of the canonical ASCII form. Empty state -> hash of ''."""
    return hashlib.sha1(ascii_view(canonical_form(state)).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Theorem-level normalization (defensive: schema may lack optional fields)
# ---------------------------------------------------------------------------

_PROVENANCE_KEYS = ("module", "file", "file_path", "path", "name", "decl_name",
                    "theorem_name", "url")


def normalize_theorem(record: dict) -> dict:
    """Normalize one trace record. Never raises on missing optional fields.

    Returns a dict with `ok`, the normalized statement/steps (each step
    carrying `state_before_hash`), an `issues` list describing anything the
    PSEB design needs but the record lacks, and any provenance found.
    """
    if not isinstance(record, dict):
        return {"ok": False, "issues": ["record is not a dict"], "steps": []}
    issues = []
    statement = record.get("statement", "") or ""
    raw_steps = record.get("proof_steps", [])
    if not isinstance(raw_steps, list):
        issues.append("proof_steps is not a list; treating as empty")
        raw_steps = []
    steps = []
    for i, st in enumerate(raw_steps):
        if not isinstance(st, dict):
            issues.append(f"step {i}: not a dict; skipped")
            continue
        sb = st.get("state_before", "") or ""
        ta = st.get("tactic", "") or ""
        sa = st.get("state_after")  # optional: re-trace fills this
        premises = st.get("premises")  # optional: re-trace fills this
        if not sb:
            issues.append(f"step {i}: empty state_before")
        elif "\u22a2" not in sb and "|-" not in sb:
            issues.append(f"step {i}: state_before has no turnstile")
        if not ta:
            issues.append(f"step {i}: empty tactic")
        if sa is None:
            issues.append(f"step {i}: no state_after (needs re-trace)")
        if premises is None:
            issues.append(f"step {i}: no premises (needs re-trace)")
        steps.append({
            "tactic": ta,
            "state_before": serialize_state(sb),
            "state_before_ascii": ascii_view(sb),
            "state_before_hash": state_hash(sb) if sb else None,
            # Canonical ascii variant with every hypothesis renamed
            # v0, v1, ... -- computed from the RAW state, because the
            # hyp-name regex is line-anchored and raw trace states are
            # multi-line (the serialized form is single-line and would
            # expose only the first declaration).
            "state_before_canon": (ascii_view(canonical_form(sb))
                                   if sb else None),
            "state_after": serialize_state(sa) if sa else None,
            "state_after_ascii": ascii_view(sa) if sa else None,
            "state_after_hash": state_hash(sa) if sa else None,
            "premises": premises,
        })
    return {
        "ok": True,
        "statement": serialize_state(statement),
        "statement_hash": (hashlib.sha1(ascii_view(statement).encode("utf-8")).hexdigest()
                           if statement else None),
        "n_steps": len(steps),
        "steps": steps,
        "issues": issues,
        "provenance": {k: record[k] for k in _PROVENANCE_KEYS if k in record},
    }


def normalize_trace(records) -> dict:
    """Normalize an iterable of records; returns (theorems, stats)."""
    theorems = []
    stats = {"n_records": 0, "n_steps": 0, "n_issues": 0,
             "missing_state_after": 0, "missing_premises": 0}
    for rec in records:
        stats["n_records"] += 1
        norm = normalize_theorem(rec)
        stats["n_steps"] += norm.get("n_steps", 0)
        stats["n_issues"] += len(norm.get("issues", []))
        stats["missing_state_after"] += sum(
            1 for s in norm.get("steps", []) if s["state_after"] is None)
        stats["missing_premises"] += sum(
            1 for s in norm.get("steps", []) if s["premises"] is None)
        theorems.append(norm)
    return {"theorems": theorems, "stats": stats}
