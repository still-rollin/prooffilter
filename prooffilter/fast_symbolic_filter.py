"""
ProofFilter -- Fast Symbolic Guard
==================================
Zero-latency filter that catches syntactic and shallow-semantic hallucinations
before they reach the neural scorer.

Design
------
A candidate tactic passes through two stages:

1. **Extraction** (`strip_markdown_and_boilerplate`): de-fence markdown,
   strip Lean comments, drop `import` lines and `example/theorem/lemma := by`
   scaffolding, and remove a redundant leading `by`. What remains should be
   the bare tactic the generator meant.

2. **Rule pipeline**: an ordered registry of small, named, independently
   testable rules (`Rule`). Rules are evaluated cheap-first; rules that need
   the parsed proof state (`needs_state=True`) run only after every
   tactic-only rule has passed, so obvious garbage never pays for state
   parsing. The first firing rule decides the verdict.

Each rule has a stable ``id`` (``category.name``), a human description, and
returns ``None`` on pass or a reason string on reject. Categories --
``extraction``, ``placeholder``, ``lean3``, ``syntax``, ``hallucination``,
``typing`` -- can be selectively enabled via the ``categories`` argument,
which makes the guard itself ablatable (e.g. "what does the typing layer
add over pure syntax?").

Public API
----------
- ``fast_symbolic_filter(state, tactic, *, categories=None) -> (bool, str)``:
  the historical entry point. Returns ``(True, "safe")`` or
  ``(False, reason)``. Signature and verdicts are backward compatible.
- ``explain(state, tactic, *, categories=None) -> GuardReport``: runs *every*
  rule without short-circuiting, for debugging and failure analysis.
- ``parse_state``, ``strip_markdown_and_boilerplate``: kept public; other
  modules import them.

Deliberate behaviour notes
--------------------------
- ``sorry``/``sorryAx`` are rejected as whole words (author decision
  2026-09-28). Comments are stripped *before* this check, so a comment
  mentioning "sorry" cannot trip it -- but a lone comment is not a tactic
  and is rejected as empty.
- A tactic that tokenizes to nothing (e.g. ``"[,]"``) is rejected. (The old
  code passed it as ``"empty_tactic"``; that was a bug -- it is not a tactic.)
- The guard is fail-open by design: it rejects only what is *certainly*
  invalid. Lemma names, complex terms, and anything it cannot judge are left
  for the neural scorer.
"""

import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

__all__ = [
    "fast_symbolic_filter",
    "explain",
    "parse_state",
    "strip_markdown_and_boilerplate",
    "GuardReport",
    "Rejection",
    "Rule",
    "RULES",
    "RULE_CATEGORIES",
]

# ---------------------------------------------------------------------------
# Precompiled patterns (module-level: compiled once, not per candidate)
# ---------------------------------------------------------------------------

_RE_FENCE_OPEN = re.compile(r'^```\w*\n?')
_RE_FENCE_CLOSE = re.compile(r'\n?```\s*$')
_RE_SCAFFOLD = re.compile(r'\b(?:example|theorem|lemma)\b.*?:=\s*by\b', re.DOTALL)
_RE_LEADING_BY = re.compile(r'^by\b\s*')
_RE_IMPORT_LINE = re.compile(r'^import\s', re.MULTILINE)

_RE_SORRY = re.compile(r'\bsorry\b')
_RE_SORRYAX = re.compile(r'\bsorryAx\b')

_RE_RW_BARE = re.compile(r'\b(rw|erw|rewrite)\s+(?!\[)\S')   # Lean 3: `rw h`
_RE_CALC_DOTS = re.compile(r'\.\.\.\s*=')                    # Lean 3 calc
_RE_EMPTY_ARGLIST = re.compile(
    r'\b(rw|erw|rewrite|simp|simp_all|dsimp)\s+(only\s+)?(\[\s*\]|\(\s*\)|\{\s*\})')
_RE_TRAILING_AT = re.compile(r'\bat\s*$')
_RE_HYPNAME_STRICT = re.compile(r'^h\d+$')
_RE_MISSING_ARG_BRACKET = re.compile(r'[\[\({]')

_DUPLICATE_TOKENS = frozenset(["rw", "apply", "exact", "simp", "left", "right"])
_BAD_IDENT_CHARS = ("$", "#", "&")
_CTX_TACTICS = frozenset(["rw", "rewrite", "simp", "simp_all", "exact", "apply",
                          "clear", "revert", "specialize", "cases", "rcases",
                          "induction"])
_HYPNAME_EXPLICIT = frozenset(['hx', 'hy', 'hz', 'hp', 'hq'])
_MISSING_ARG_TACTICS = frozenset(["rw", "rewrite", "exact", "apply"])
_ARROW_TOKENS = ("→", "->", "∀", "forall", "Π", "Pi", "¬", "Not")

RULE_CATEGORIES = ("extraction", "placeholder", "lean3", "syntax",
                   "hallucination", "typing")
# Note: "extraction" is synthetic -- no registered Rule carries it. It names
# the entry-point stage (strip_markdown_and_boilerplate) whose failures are
# reported as extraction.empty / extraction.malformed. That stage always
# runs, even when `categories=` restricts the rule pipeline: you cannot
# ablate extraction away because every rule judges the extracted tactic.


# ---------------------------------------------------------------------------
# State parsing
# ---------------------------------------------------------------------------

def parse_state(state_str: str) -> Tuple[Dict[str, str], str]:
    """
    Splits a Lean tactic state into local context and goal.
    Returns: dict of (hyp_name -> hyp_type), and goal_string.

    A state looks like::

        n : ℕ
        hn : n = 0
        ⊢ n + 1 = 1

    Lines before the first `⊢` of the form `names : type` contribute
    hypotheses (multi-name lines like `a b : ℕ` are split). Only lowercase-
    leading names are kept: Mathlib convention is lowercase locals, and this
    keeps global/uppercase names out of the hallucination check's way.

    If no `⊢` line is present (declaration-style or malformed state), the
    goal is "". Typing rules then fail open by design: an unparseable *state*
    must never cause a *tactic* rejection -- the state comes from the prover,
    not the generator, so uncertainty here is the prover's, not the
    candidate's.
    """
    context: Dict[str, str] = {}
    goal = ""
    for line in state_str.split('\n'):
        if '⊢' in line:
            goal = line.split('⊢')[1].strip()
            break
        parts = line.split(':')
        if len(parts) >= 2:
            names_part = parts[0].strip()
            type_part = ":".join(parts[1:]).strip()  # rejoin: types may contain ':'
            for n in names_part.split():
                clean_n = n.strip('()[]{},')
                if clean_n and clean_n[0].islower():
                    context[clean_n] = type_part
    return context, goal


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

class _MalformedExtraction(ValueError):
    """The extraction stage could not faithfully recover a tactic.

    Currently raised for an unterminated `/-` block comment: the old code
    silently dropped the remainder of the input, so downstream rules judged
    a truncated tactic without anyone knowing. The public entry points
    translate this into an explicit `extraction.malformed` rejection.
    """


def _strip_comments(s: str) -> str:
    """Remove Lean `--` line comments and `/- ... -/` block comments.

    Hand-rolled lexer rather than a regex because Lean block comments *nest*
    and `--` inside a string literal is not a comment. A comment mentioning
    e.g. "sorry" must not trip the placeholder rule, and LLM outputs
    routinely interleave explanatory comments with tactics.

    Raises:
        _MalformedExtraction: if a `/-` block comment is never closed.
    """
    out: List[str] = []
    i, n = 0, len(s)
    depth = 0  # block-comment nesting depth
    while i < n:
        if depth:
            if s.startswith('/-', i):
                depth += 1
                i += 2
            elif s.startswith('-/', i):
                depth -= 1
                i += 2
            else:
                i += 1
            continue
        c = s[i]
        if c == '"':
            # String literal: copy verbatim, honouring backslash escapes, so a
            # `--` or `/-` inside a string is never mistaken for a comment.
            j = i + 1
            while j < n:
                if s[j] == '\\':
                    j += 2
                    continue
                if s[j] == '"':
                    j += 1
                    break
                j += 1
            out.append(s[i:j])
            i = j
            continue
        if s.startswith('/-', i):
            depth = 1
            i += 2
            continue
        if s.startswith('--', i):
            j = s.find('\n', i)  # line comment: skip to newline, keep the newline
            i = n if j == -1 else j
            continue
        out.append(c)
        i += 1
    if depth:
        # Unterminated block comment: we cannot know where the tactic text
        # resumes, so fail loudly instead of judging the truncated prefix.
        raise _MalformedExtraction("unterminated /- block comment")
    return ''.join(out)


def strip_markdown_and_boilerplate(tactic_str: str) -> str:
    """Reduce raw LLM output to the bare tactic it meant.

    Real generator output is almost always ```lean ... ``` fenced, interleaved
    with `--`/`/- -/` comments, and often wraps the tactic in a full
    import/example/:=/by scaffold. Without this, the fence token becomes the
    "first word" every downstream check inspects, and each check silently
    no-ops on garbage instead of the real tactic.

    Raises:
        _MalformedExtraction: if comment stripping finds an unterminated
            `/-` block comment. Propagates to the caller: the two public
            entry points (`fast_symbolic_filter`, `explain`) convert it to
            an explicit `extraction.malformed` rejection.
    """
    s = tactic_str.strip()
    if s.startswith("```"):
        s = _RE_FENCE_OPEN.sub('', s)
        s = _RE_FENCE_CLOSE.sub('', s)
        s = s.strip()
    # Single-backtick inline-code wrapping (`tactic`): a distinct real pattern
    # from smaller/instruct models that never emit a triple fence.
    if len(s) > 1 and s.startswith("`") and s.endswith("`") and s.count("`") == 2:
        s = s[1:-1].strip()
    s = _strip_comments(s)
    s = '\n'.join(l for l in s.split('\n') if not _RE_IMPORT_LINE.match(l.strip()))
    s = s.strip()
    # Only strip a "declaration := by" prefix (example/theorem/lemma ... := by),
    # which marks a full-file wrapper around the real tactic. Do NOT match on
    # `have ... := by`: a standalone `have h : ... := by` is itself a complete,
    # valid tactic step (common in real structured proofs), not boilerplate.
    m = _RE_SCAFFOLD.search(s)
    if m:
        s = s[m.end():].strip()
    # LLMs asked to complete "... := by" frequently answer starting with a
    # redundant leading "by" (echoing the prompt's own "by"). Left in place,
    # "by" becomes the first token every downstream check inspects instead of
    # the real tactic -- the same silent no-op failure mode as the fence case.
    s = _RE_LEADING_BY.sub('', s).strip()
    return s


def _tokenize(tactic: str) -> List[str]:
    """Whitespace tokens with `[`, `]`, `,` erased (they delimit arguments).

    `(`/`)`/`{`/`}` are deliberately kept: the bracket-balance and
    empty-argument rules need to see them.
    """
    return tactic.replace('[', ' ').replace(']', ' ').replace(',', ' ').split()


def _hyp_args(tokens: List[str]) -> List[str]:
    """Arguments that look like local hypotheses (`h1`, `x`, ...)."""
    args = []
    for t in tokens[1:]:
        # Standard mathlib convention: locals start with a lowercase letter.
        if t and t[0].islower() and t not in ('at', 'with', 'using'):
            args.append(t)
    return args


def _looks_like_local_hyp(name: str) -> bool:
    """Conservative 'is this name-shaped like a local hypothesis' test.

    Only names that *strongly* look local (h1, h_foo, hx, ...) are flagged by
    the hallucination rule. Anything else -- lemma names, global constants --
    is left for the neural scorer, which has the full vocabulary to judge it.
    """
    return (_RE_HYPNAME_STRICT.match(name) is not None
            or name.startswith('h_')
            or name in _HYPNAME_EXPLICIT)


# ---------------------------------------------------------------------------
# Rule infrastructure
# ---------------------------------------------------------------------------

@dataclass
class _TacticView:
    """Everything a rule may inspect about one candidate.

    ``ctx``/``goal`` are filled lazily: rules with ``needs_state=True`` only
    run after every tactic-only rule has passed, so obvious garbage never pays
    for state parsing (cheap-first pipeline ordering).
    """
    tactic: str
    tokens: List[str]
    fw: str                      # first word: the tactic command
    ctx: Optional[Dict[str, str]] = None
    goal: Optional[str] = None


@dataclass(frozen=True)
class Rule:
    """A single symbolic check.

    ``check`` receives the tactic view and returns ``None`` on pass or a
    human-readable reason string on reject. Rules must be pure and fast.
    """
    id: str                      # "category.name", stable across versions
    category: str                # one of RULE_CATEGORIES
    description: str
    needs_state: bool
    check: Callable[[_TacticView], Optional[str]]


@dataclass(frozen=True)
class Rejection:
    rule: str                    # rule id that fired, e.g. "placeholder.sorry"
    reason: str                  # human-readable explanation


@dataclass
class GuardReport:
    """Full per-rule outcome, for debugging and failure analysis."""
    passed: bool
    reason: str                  # "safe" or the first firing rule's reason
    fired_rule: Optional[str]    # rule id that decided the verdict
    evaluations: List[Tuple[str, bool, Optional[str]]] = field(default_factory=list)
    # each entry: (rule_id, passed, reason_or_None)


# ---------------------------------------------------------------------------
# Rules (in pipeline order: cheapest and most certain first)
# ---------------------------------------------------------------------------

def _check_sorry(v: _TacticView) -> Optional[str]:
    # `sorry` closes any goal with only a warning, so it can never appear in a
    # completed valid proof -- yet generators emit it routinely. Reject it and
    # `sorryAx` (the axiom behind it) as whole words, so identifiers merely
    # containing the substring (e.g. a hypothesis `hsorry`) are unaffected.
    if _RE_SORRY.search(v.tactic) or _RE_SORRYAX.search(v.tactic):
        return "placeholder: sorry/sorryAx can never appear in a completed proof"
    return None


def _check_rw_bare(v: _TacticView) -> Optional[str]:
    # rw/erw/rewrite mandate a bracketed lemma list in Lean 4; bare `rw h` is
    # Lean 3 leakage and a guaranteed kernel parse error.
    if _RE_RW_BARE.search(v.tactic):
        return "lean3_syntax: rw/erw/rewrite requires a bracketed argument list"
    return None


def _check_trailing_comma(v: _TacticView) -> Optional[str]:
    # Trailing comma after a tactic (Lean 3 used commas to sequence tactics).
    if v.tactic.rstrip().endswith(','):
        return "lean3_syntax: trailing comma (Lean 3 tactic-block style)"
    return None


def _check_calc_dots(v: _TacticView) -> Optional[str]:
    # `calc` chains using `...` continuation are Lean 3 only.
    if _RE_CALC_DOTS.search(v.tactic):
        return "lean3_syntax: '...' calc continuation is not valid Lean 4"
    return None


def _check_empty_arglist(v: _TacticView) -> Optional[str]:
    # An empty rule/lemma list (`rw []`, `simp ()`, `simp only {}`) is never
    # meaningful. But `[]`, `()`, `{}` are legitimate *terms* (`exact []`
    # proves `List` goals, `exact ()` proves `Unit`), so only reject them in
    # argument position of a rule-taking tactic.
    if _RE_EMPTY_ARGLIST.search(v.tactic):
        return "syntax_error: empty argument list"
    return None


def _check_spam_repetition(v: _TacticView) -> Optional[str]:
    # What marks spam/hallucinated filler (e.g. "exact a a a a ...") is that
    # most tokens are the *same repeated token*, not that the candidate is
    # merely long -- genuine multi-`have` proofs legitimately run long.
    toks = v.tactic.split()
    if len(toks) > 8:
        most_common = max(toks.count(t) for t in set(toks))
        if most_common / len(toks) > 0.5:
            return "spam_guard: degenerate token repetition"
    return None


def _check_length_cap(v: _TacticView) -> Optional[str]:
    if len(v.tactic) > 2000:
        return "spam_guard: tactic exceeds sane length cap"
    return None


def _strip_string_literals(t: str) -> str:
    """Blank out `"..."` / `'...'` literals, honouring backslash escapes.

    Bracket counting must not see brackets that live inside string or char
    literals (e.g. `exact "("` or a tactic mentioning `"f(x)"`). An
    unterminated literal consumes to end-of-input: the tactic is broken
    anyway, and other rules will say so -- counting must never raise.
    """
    out: List[str] = []
    i, n = 0, len(t)
    while i < n:
        c = t[i]
        if c in ('"', "'"):
            j = i + 1
            while j < n:
                if t[j] == '\\':
                    j += 2
                    continue
                if t[j] == c:
                    j += 1
                    break
                j += 1
            out.append('""')
            i = j
            continue
        out.append(c)
        i += 1
    return ''.join(out)


def _check_bracket_balance(v: _TacticView) -> Optional[str]:
    # Count on the tactic with string/char literals blanked: a paren inside
    # `exact "("` is data, not syntax, and must not trip this rule.
    t = _strip_string_literals(v.tactic)
    if (t.count('(') != t.count(')') or t.count('[') != t.count(']')
            or t.count('{') != t.count('}')):
        return "syntax_error: unbalanced brackets or parentheses"
    return None


def _check_trailing_at(v: _TacticView) -> Optional[str]:
    if v.tokens[-1] == "at":
        return "syntax_error: trailing 'at' without target"
    return None


def _check_duplicate_token(v: _TacticView) -> Optional[str]:
    for a, b in zip(v.tokens, v.tokens[1:]):
        if a == b and a in _DUPLICATE_TOKENS:
            return f"syntax_error: consecutive duplicate token '{a}'"
    return None


def _check_bad_identifier(v: _TacticView) -> Optional[str]:
    for t in v.tokens:
        # A token starting with a letter but containing non-Lean symbols.
        if len(t) > 1 and t[0].isalpha():
            if any(bad in t for bad in _BAD_IDENT_CHARS):
                return f"syntax_error: invalid character in identifier '{t}'"
    return None


def _check_hallucination(v: _TacticView) -> Optional[str]:
    # Hard hallucination check: a hypothesis-shaped argument (h1, h_foo, hx)
    # that is absent from the parsed context is certainly made up. Anything
    # else is left for the neural scorer.
    assert v.ctx is not None
    if v.fw in _CTX_TACTICS:
        for hyp in _hyp_args(v.tokens):
            if hyp not in v.ctx and _looks_like_local_hyp(hyp):
                return f"hallucination: {hyp} not found in state"
    return None


def _check_missing_args(v: _TacticView) -> Optional[str]:
    # A bracketed argument still counts: `exact []` is the empty-list *term*,
    # not a missing argument (the tokenizer erased `[]`, so consult the raw
    # tactic for bracket characters).
    if v.fw in _MISSING_ARG_TACTICS and len(v.tokens) == 1:
        if not _RE_MISSING_ARG_BRACKET.search(v.tactic[len(v.fw):]):
            return f"missing_args: {v.fw} requires arguments"
    return None


def _check_goal_echo(v: _TacticView) -> Optional[str]:
    # A verbatim copy of the goal statement is not a tactic -- `exact`/`show`
    # *of* the goal wrapped in a command is a different (allowed) shape.
    # Beyond the syntax error, pure echo maximises the lexical prior for
    # free, so this also closes a prior-gaming vector at the cheapest stage.
    # Skipped when the goal is empty (no turnstile): fail open.
    assert v.ctx is not None and v.goal is not None
    if v.goal and v.tactic.strip() == v.goal.strip():
        return "syntax_error: tactic is a verbatim copy of the goal"
    return None


def _check_constructor_or(v: _TacticView) -> Optional[str]:
    # `constructor` splits one constructor application; on an `Or` goal the
    # generator meant `left`/`right`.
    assert v.goal is not None
    if v.fw == "constructor" and "∨" in v.goal:
        return "type_mismatch: constructor on OR goal (use left/right)"
    return None


def _check_left_right_or(v: _TacticView) -> Optional[str]:
    # `left`/`right` need a disjunctive goal. Skipped when no goal was parsed:
    # with no information, "non-OR goal" is unprovable -- fail open, in line
    # with every other typing rule (see _check_intro_non_pi).
    assert v.goal is not None
    if v.fw in ("left", "right") and v.goal:
        if "∨" not in v.goal and "\\/" not in v.goal:
            return f"type_mismatch: {v.fw} on non-OR goal"
    return None


def _check_intro_non_pi(v: _TacticView) -> Optional[str]:
    # `intro` only makes sense on pi/implication/forall goals (including `¬P`,
    # which is `P → False`). On anything else it is a guaranteed kernel
    # error. Skipped when no goal was parsed (bare declarations): there we
    # stay fail-open rather than guess.
    assert v.goal is not None
    if v.fw in ("intro", "intros") and v.goal:
        if not any(s in v.goal for s in _ARROW_TOKENS):
            return f"type_mismatch: {v.fw} on non-implication goal"
    return None


def _check_rw_equality(v: _TacticView) -> Optional[str]:
    # `rw` needs its first argument to be an equality or iff. Only checked
    # when the argument is a known local -- otherwise fail open.
    assert v.ctx is not None
    if v.fw in ("rw", "rewrite"):
        args = _hyp_args(v.tokens)
        if args and args[0] in v.ctx:
            arg_type = v.ctx[args[0]]
            if not any(s in arg_type for s in ("=", "↔", "Iff", "Eq")):
                return (f"semantic_mismatch: rw on {args[0]} which is not an "
                        f"equality. Type: {arg_type}")
    return None


def _check_apply_implication(v: _TacticView) -> Optional[str]:
    # `apply` needs an implication/forall (or something whose type is exactly
    # the goal). Only checked for known locals -- otherwise fail open.
    assert v.ctx is not None and v.goal is not None
    if v.fw == "apply":
        args = _hyp_args(v.tokens)
        if args and args[0] in v.ctx:
            arg_type = v.ctx[args[0]]
            if not any(s in arg_type for s in ("→", "->", "∀")):
                if arg_type.strip() != v.goal.strip():
                    return (f"semantic_mismatch: apply on {args[0]} which is not "
                            f"an implication. Type: {arg_type}")
    return None


# The registry: order is the pipeline. Tactic-only rules run first (cheap);
# state rules run after, with the state parsed lazily on first need.
RULES: List[Rule] = [
    Rule("placeholder.sorry", "placeholder",
         "Reject sorry/sorryAx placeholders outright", False, _check_sorry),
    Rule("lean3.rw_bare", "lean3",
         "Lean 3 leakage: rw/erw/rewrite without brackets", False, _check_rw_bare),
    Rule("lean3.trailing_comma", "lean3",
         "Lean 3 leakage: trailing comma sequencing", False, _check_trailing_comma),
    Rule("lean3.calc_dots", "lean3",
         "Lean 3 leakage: '...' calc continuation", False, _check_calc_dots),
    Rule("syntax.empty_arglist", "syntax",
         "Empty argument list to a rule-taking tactic", False, _check_empty_arglist),
    Rule("syntax.spam_repetition", "syntax",
         "Degenerate token repetition (spam/hallucinated filler)", False,
         _check_spam_repetition),
    Rule("syntax.length_cap", "syntax",
         "Absolute length cap", False, _check_length_cap),
    Rule("syntax.unbalanced_brackets", "syntax",
         "Unbalanced (), [], {}", False, _check_bracket_balance),
    Rule("syntax.trailing_at", "syntax",
         "Trailing 'at' without target", False, _check_trailing_at),
    Rule("syntax.duplicate_token", "syntax",
         "Consecutive duplicate tactic tokens", False, _check_duplicate_token),
    Rule("syntax.bad_identifier", "syntax",
         "Invalid characters inside identifiers", False, _check_bad_identifier),
    Rule("hallucination.unknown_hyp", "hallucination",
         "Hypothesis-shaped argument absent from context", True, _check_hallucination),
    Rule("syntax.missing_args", "syntax",
         "Argument-taking tactic with no arguments", False, _check_missing_args),
    Rule("syntax.goal_echo", "syntax",
         "Verbatim copy of the goal (not a tactic)", True, _check_goal_echo),
    Rule("typing.constructor_or", "typing",
         "constructor on an Or goal", True, _check_constructor_or),
    Rule("typing.left_right_or", "typing",
         "left/right on a non-Or goal", True, _check_left_right_or),
    Rule("typing.intro_non_pi", "typing",
         "intro on a non-implication goal", True, _check_intro_non_pi),
    Rule("typing.rw_non_equality", "typing",
         "rw on a hypothesis that is not an equality", True, _check_rw_equality),
    Rule("typing.apply_non_implication", "typing",
         "apply on a hypothesis that is not an implication", True,
         _check_apply_implication),
]


def _active_rules(categories) -> List[Rule]:
    if categories is None:
        return RULES
    wanted = set(categories)
    unknown = wanted - set(RULE_CATEGORIES)
    if unknown:
        raise ValueError(f"unknown guard categories: {sorted(unknown)}; "
                         f"valid: {list(RULE_CATEGORIES)}")
    return [r for r in RULES if r.category in wanted]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def fast_symbolic_filter(state_str: str, tactic_str: str,
                         *, categories=None) -> Tuple[bool, str]:
    """
    Returns (True, "safe") if the tactic survives, (False, reason) if it is
    definitely invalid.

    ``categories`` optionally restricts the pipeline to a subset of rule
    categories (e.g. ``{"syntax"}``), which makes the guard itself ablatable.
    The default runs the full pipeline.
    """
    try:
        tactic = strip_markdown_and_boilerplate(tactic_str)
    except _MalformedExtraction as e:
        # The input was truncated mid-comment: report it explicitly instead
        # of judging whatever happened to precede the truncation.
        return False, f"extraction.malformed: {e}"
    if not tactic:
        return False, "empty_after_extraction"
    tokens = _tokenize(tactic)
    if not tokens:
        # e.g. "[,]" -- tokenizes to nothing. Not a tactic; the old code
        # passed this as "empty_tactic", which was a bug.
        return False, "empty_after_tokenize"

    view = _TacticView(tactic=tactic, tokens=tokens, fw=tokens[0])
    for rule in _active_rules(categories):
        if rule.needs_state and view.ctx is None:
            view.ctx, view.goal = parse_state(state_str)
        reason = rule.check(view)
        if reason is not None:
            return False, reason
    return True, "safe"


def explain(state_str: str, tactic_str: str, *, categories=None) -> GuardReport:
    """Run *every* rule without short-circuiting; for debugging and analysis.

    Returns a GuardReport with the per-rule outcomes and the verdict the
    pipeline would have produced (first firing rule wins).
    """
    try:
        tactic = strip_markdown_and_boilerplate(tactic_str)
    except _MalformedExtraction as e:
        reason = f"extraction.malformed: {e}"
        return GuardReport(False, reason, "extraction.malformed",
                           [("extraction.malformed", False, reason)])
    if not tactic:
        return GuardReport(False, "empty_after_extraction", "extraction.empty",
                           [("extraction.empty", False, "empty_after_extraction")])
    tokens = _tokenize(tactic)
    if not tokens:
        return GuardReport(False, "empty_after_tokenize", "extraction.empty",
                           [("extraction.empty", False, "empty_after_tokenize")])

    view = _TacticView(tactic=tactic, tokens=tokens, fw=tokens[0])
    evaluations: List[Tuple[str, bool, Optional[str]]] = []
    fired: Optional[Rejection] = None
    for rule in _active_rules(categories):
        if rule.needs_state and view.ctx is None:
            view.ctx, view.goal = parse_state(state_str)
        reason = rule.check(view)
        evaluations.append((rule.id, reason is None, reason))
        if reason is not None and fired is None:
            fired = Rejection(rule.id, reason)
    if fired is None:
        return GuardReport(True, "safe", None, evaluations)
    return GuardReport(False, fired.reason, fired.rule, evaluations)


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def _self_test() -> int:
    failures = 0

    def test(state, tac, expected_pass):
        nonlocal failures
        passed, reason = fast_symbolic_filter(state, tac)
        ok = passed == expected_pass
        failures += not ok
        print(f"{'✅' if ok else '❌'} [{expected_pass}] {tac[:28]:<30} | {reason}")

    print("--- Guard self-test: verdicts ---")
    st1 = "n : ℕ\nhn : n = 0\n⊢ n + 1 = 1"
    st2 = "P Q : Prop\nh : P\n⊢ P ∨ Q"
    st3 = "A : Type\nf : A → A\nhf : ∀ x, f x = x\n⊢ f a = a"

    # Valid
    test(st1, "rw [hn]", True)
    test(st2, "left", True)
    test(st3, "apply hf", True)

    # Hallucinations
    test(st1, "rw [h_fake]", False)
    test(st1, "exact h2", False)

    # Semantic type mismatch
    test(st1, "left", False)
    test(st1, "constructor", True)
    test(st2, "rw [h]", False)
    test(st2, "apply h", False)

    # intro / intros
    st_forall = "n : ℕ\n⊢ ∀ m : ℕ, m = m"
    st_neg = "P : Prop\nh : P\n⊢ ¬P"
    test(st1, "intro h", False)
    test(st1, "intros h", False)
    test(st_forall, "intro m", True)
    test(st_neg, "intro h", True)

    # Empty argument lists vs legitimate empty-bracket terms
    test(st1, "rw []", False)
    test(st1, "simp ()", False)
    test(st1, "simp only []", False)
    test(st1, "rw [h]", True)
    test(st1, "exact ()", True)
    st_list = "⊢ List Nat"
    test(st_list, "exact []", True)
    test(st1, "exact", False)

    # Other syntax rules
    test(st1, "rw hn at", False)
    test(st1, "rw rw hn", False)
    test(st1, "exact h$", False)
    test(st1, "apply (hf", False)
    test(st1, "[,]", False)                       # tokenizes to nothing

    # Sorry placeholders
    test(st1, "sorry", False)
    test(st1, "exact sorry", False)
    test(st1, "have h_echo : n + 1 = 1 := by sorry", False)
    test(st1, "exact sorryAx", False)
    test(st1, "```lean\nsorry\n```", False)
    st_sorry = "n : ℕ\nhsorry : n = 0\n⊢ n + 1 = 1"
    test(st_sorry, "rw [hsorry]", True)

    # Comments: stripped before checks; a lone comment is not a tactic
    test(st1, "-- try sorry if stuck\nrw [hn]", True)
    test(st1, "/- sorry -/ rw [hn]", True)
    test(st1, "/- outer /- sorry -/ still comment -/ rw [hn]", True)  # nesting
    # Unterminated block comment: explicit malformed-extraction rejection,
    # not a silent judgment of the truncated prefix
    p, reason = fast_symbolic_filter(st1, "rw [hn] /- never closed")
    ok = (not p) and reason.startswith("extraction.malformed")
    failures += not ok
    print(f"{'✅' if ok else '❌'} [False] unterminated /-  | {reason}")
    p, _ = fast_symbolic_filter(st1, "/- never closed")
    failures += p
    print(f"{'✅' if not p else '❌'} [False] lone unterminated /-")

    # Brackets inside string/char literals are data, not syntax
    test(st1, 'exact "hi ("', True)          # was: false unbalanced reject
    test(st1, "exact '('", True)             # char literal, not syntax
    test(st1, 'rw [hn] /- "(" -/ ', True)    # bracket inside a comment
    test(st1, "apply (hf", False)           # still caught when real

    # Goal echo: a verbatim copy of the goal is not a tactic
    test(st2, "P ∨ Q", False)
    test(st2, "show P ∨ Q", True)            # wrapped in a command: allowed
    test("no turnstile here", "left", True)  # missing ⊢: typing fails open
    test(st1, "-- just a comment", False)
    test(st1, 'exact "a -- b"', True)             # -- inside strings is kept

    # Extraction robustness
    test(st1, "```lean\nrw [hn]\n```", True)
    test(st1, "import Mathlib\nrw [hn]", True)
    test(st1, "theorem foo : True := by trivial", True)  # scaffold stripped
    test(st1, "by rw [hn]", True)                        # redundant leading by
    test(st1, "", False)
    test(st1, "   ", False)

    print("\n--- Guard self-test: explain() ---")
    rep = explain(st1, "exact sorry")
    ok = (not rep.passed and rep.fired_rule == "placeholder.sorry"
          and len(rep.evaluations) == len(RULES)
          and all(r == "placeholder.sorry" or p for r, p, _ in rep.evaluations))
    failures += not ok
    print(f"{'✅' if ok else '❌'} explain() reports placeholder.sorry, evaluates all rules")
    rep2 = explain(st1, "rw [hn]")
    ok = rep2.passed and rep2.fired_rule is None and all(p for _, p, _ in rep2.evaluations)
    failures += not ok
    print(f"{'✅' if ok else '❌'} explain() on valid tactic: all rules pass")

    print("\n--- Guard self-test: category ablation ---")
    p, _ = fast_symbolic_filter(st1, "intro h", categories={"syntax"})
    ok = p  # typing rules disabled -> intro no longer rejected
    failures += not ok
    print(f"{'✅' if ok else '❌'} categories={{'syntax'}} skips typing rules")
    p, _ = fast_symbolic_filter(st1, "rw []", categories={"typing"})
    ok = p  # syntax rules disabled -> empty arglist no longer rejected
    failures += not ok
    print(f"{'✅' if ok else '❌'} categories={{'typing'}} skips syntax rules")
    try:
        fast_symbolic_filter(st1, "rw [hn]", categories={"nope"})
        ok = False
    except ValueError:
        ok = True
    failures += not ok
    print(f"{'✅' if ok else '❌'} unknown category raises ValueError")

    print("\n--- Guard self-test: totality fuzz (must never raise) ---")
    adversarial_tactics = [
        "", " ", "\n\n\n", "[,]", "[]", "()", "{}", "```", "```lean",
        "sorry", "Sorry", "SORRY", "-- comment", "/- block -/", "/- unclosed",
        '"unterminated string', '"-- not a comment"', "rw [", "rw []]", "(((",
        "exact " + "x" * 10000, "· sorry", "·", "at", "by", "by by by",
        "intro", "exact", "apply", "rw", "simp only", "have h : T := by",
        "a b c d e f g h i j k l m", "ñ unicode τactic", "\t\r\n ",
    ]
    adversarial_states = ["", "no turnstile here", "⊢", "⊢ True", "a : ",
                          "x : ℕ\n⊢ " + "y" * 5000]
    try:
        for s in adversarial_states:
            for t in adversarial_tactics:
                fast_symbolic_filter(s, t)
                explain(s, t)
        print("✅ no exceptions across "
              f"{len(adversarial_states) * len(adversarial_tactics) * 2} calls")
    except Exception as e:  # noqa: BLE001 -- the test itself must not hide it
        failures += 1
        print(f"❌ raised {type(e).__name__}: {e}")

    print(f"\n{len(RULES)} rules registered across "
          f"{len({r.category for r in RULES})} categories.")
    print("Symbolic script done!"
          f" {'ALL PASS' if failures == 0 else f'{failures} FAILURES'}")
    return failures


if __name__ == "__main__":
    raise SystemExit(1 if _self_test() else 0)
