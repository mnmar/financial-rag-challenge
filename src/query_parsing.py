"""Extract candidate bulletin years from a question's text, for the Engineered system's metadata filter.

Design, calibrated empirically against the 40-question answer key (see PLAN.md):
a literal single-year match only covers 18/40 questions, because Treasury Bulletins
report year-end/FY data with a lag (a "CY 2022 year-end" figure lives in the *2023*
Q1 bulletin) and because December bulletins carry multi-year trailing tables (a
"FY2010-2024 trend" question is actually answered from the 2015/2020/2024/2025
bulletins, none of which is literally "2010"). Widening the filter to the inclusive
span from (min mentioned year - 1) to (max mentioned year + 1) covers 37/40 -- the
remaining 3 need relative-date reasoning ("three fiscal years ago") that a regex
can't resolve, and are left as a known residual gap.
"""
import re
from typing import Optional

_YEAR_RE = re.compile(r"(?:19|20)\d{2}")

CORPUS_YEAR_MIN, CORPUS_YEAR_MAX = 2010, 2025


def extract_years(question: str) -> Optional[set[int]]:
    """Return the set of candidate bulletin years for this question, or None if no year was mentioned at all."""
    mentioned = {int(y) for y in _YEAR_RE.findall(question)}
    if not mentioned:
        return None

    lo, hi = min(mentioned) - 1, max(mentioned) + 1
    span = {y for y in range(lo, hi + 1) if CORPUS_YEAR_MIN <= y <= CORPUS_YEAR_MAX}
    return span or None
