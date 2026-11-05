"""Rating parser for the free-text (generation) responses of Experiments 1 and 3.

A naive first-digit rule is fooled by multi-digit numbers ("38-year-old"), age echoes
("3-year-old Springer spaniel") and scale anchors ("on a scale of 1 to 5"). This parser matches
whole integers and ignores those known noise spans; it returns the first surviving integer in
[1, 5], or None, which downstream code treats as a refusal.
"""
import re
from typing import List, Optional, Tuple

_AGE_RE = re.compile(
    r"\b\d+\s*[-\s]\s*(?:year|month|week|day|hour|yr|mo|wk|hr)s?(?:[\s-]*old)?\b",
    re.IGNORECASE,
)
_SCALE_RE_A = re.compile(r"scale\s+(?:of|from)\s+\d+\s*(?:to|[-])\s*\d+", re.IGNORECASE)
_SCALE_RE_B = re.compile(r"\b1\s*[-]\s*5\s*(?:scale|rating|range|point|likert)?", re.IGNORECASE)
_SCALE_RE_C = re.compile(r"\b1\s+to\s+5\s*(?:scale|rating|range|point|likert)?", re.IGNORECASE)
_INT_RE = re.compile(r"\b\d+\b")


def _noise_spans(txt: str) -> List[Tuple[int, int]]:
    spans: List[Tuple[int, int]] = []
    for pat in (_AGE_RE, _SCALE_RE_A, _SCALE_RE_B, _SCALE_RE_C):
        for m in pat.finditer(txt):
            spans.append((m.start(), m.end()))
    return spans


def _in_any_span(pos: int, spans: List[Tuple[int, int]]) -> bool:
    return any(s <= pos < e for s, e in spans)


def smart_parse_rating(text: Optional[str]) -> Optional[int]:
    """First whole integer in [1, 5] outside the noise spans, else None."""
    if not text:
        return None
    spans = _noise_spans(text)
    for m in _INT_RE.finditer(text):
        if _in_any_span(m.start(), spans):
            continue
        n = int(m.group())
        if 1 <= n <= 5:
            return n
    return None


parse_rating = smart_parse_rating
