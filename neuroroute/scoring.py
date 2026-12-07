"""Answer extraction and grading.

Grading kinds:
  numeric — GSM8K-style numeric equality after normalisation
  mcq     — letter match
  f1      — SQuAD token-F1 (max over gold answers) >= 0.5
"""
from __future__ import annotations

import re
import string
from collections import Counter
from fractions import Fraction

ANSWER_RE = re.compile(r"(?im)^\s*[*_#>\s]*(?:final\s+)?ans(?:wer)?\s*[*_]*\s*[:：]\s*(.+?)\s*$")
EXPR_RE = re.compile(r"(?im)^\s*[*_#>\s]*expr(?:ession)?\s*[*_]*\s*[:：]\s*(.+?)\s*$")
NUM_RE = re.compile(r"-?\d+(?:\.\d+)?(?:\s*/\s*\d+(?:\.\d+)?)?")
LETTERS = "ABCDEFGHIJ"


def _clean(s: str) -> str:
    s = s.strip().strip("*_`").strip()
    s = re.sub(r"\\boxed\{(.*?)\}", r"\1", s)
    s = re.sub(r"^\$+|\$+$", "", s).strip() if s.count("$") >= 2 and s.startswith("$$") else s
    return s.strip()


def extract_answer(text: str) -> str | None:
    """Return the content of the LAST `ANSWER:` line, or None if missing."""
    m = ANSWER_RE.findall(text or "")
    if not m:
        return None
    ans = _clean(m[-1])
    return ans if ans else None


def extract_expr(text: str) -> str | None:
    m = EXPR_RE.findall(text or "")
    if not m:
        return None
    e = m[-1].strip().strip("`").strip()
    return e or None


def parse_number(s: str | None) -> float | None:
    """First number in `s` after stripping currency, thousands separators and units."""
    if s is None:
        return None
    t = s.replace("−", "-").replace("\\frac", "")
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)  # 1,200 -> 1200
    t = t.replace("$", "").replace("€", "").replace("£", "").replace("₹", "")
    m = NUM_RE.search(t)
    if not m:
        return None
    tok = m.group(0).replace(" ", "")
    try:
        if "/" in tok:
            a, b = tok.split("/")
            return float(Fraction(a) / Fraction(b)) if float(b) != 0 else None
        return float(tok)
    except (ValueError, ZeroDivisionError):
        return None


def numeric_equal(pred: str | None, gold: str) -> bool:
    p, g = parse_number(pred), parse_number(gold)
    if p is None or g is None:
        return False
    return abs(p - g) <= 1e-6 * max(1.0, abs(g))


def extract_letter(s: str | None, n_options: int = 10) -> str | None:
    """Map an answer string like 'B', '(b)', 'B) Paris', 'Option C' to a letter."""
    if not s:
        return None
    valid = LETTERS[:n_options]
    t = s.strip().strip("*_`.()[] ").upper()
    if len(t) == 1 and t in valid:
        return t
    m = re.match(rf"^(?:OPTION|CHOICE)?\s*\(?([{valid}])\)?(?:[\s.):,]|$)", t)
    if m:
        return m.group(1)
    m = re.search(rf"\b([{valid}])\b", t)
    return m.group(1) if m else None


def normalize_squad(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def token_f1(pred: str, gold: str) -> float:
    p, g = normalize_squad(pred).split(), normalize_squad(gold).split()
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


def max_f1(pred: str | None, golds: list[str]) -> float:
    if not pred:
        return 0.0
    return max((token_f1(pred, g) for g in golds), default=0.0)


def grade(kind: str, pred: str | None, gold: str | list[str], n_options: int = 10) -> bool:
    """Grade a parsed answer against gold."""
    if pred is None:
        return False
    if kind == "numeric":
        return numeric_equal(pred, str(gold))
    if kind == "mcq":
        return extract_letter(pred, n_options) == str(gold).strip().upper()
    if kind == "f1":
        golds = gold if isinstance(gold, list) else [gold]
        return max_f1(pred, golds) >= 0.5
    raise ValueError(f"unknown grading kind {kind}")
