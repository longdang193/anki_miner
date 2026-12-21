'''High-confidence, advisory checks for source text shown while curating.'''

from __future__ import annotations

import re
from decimal import Decimal

# A case frequency is necessarily a share of the whole; an increase, index
# value, or performance percentage is not. Deliberately do not infer scope
# from a bare number, or guess the intended correction.
_GERMAN_CASE_SHARE = re.compile(
    r"\bin\s+(?P<percent>[-+\u2212]?[0-9]{1,9}(?:,[0-9]{1,9})?)\s+"
    r"Prozent\s+der\s+F\u00e4lle\b",
    re.IGNORECASE,
)


def has_impossible_case_share(text: str, language: str | None) -> bool:
    '''Return whether a narrowly identified German case frequency is outside 0-100%.'''
    if not language or language.casefold().replace("_", "-").split("-", 1)[0] != "de":
        return False
    return any(
        not 0 <= Decimal(match["percent"].replace(",", ".").replace("\u2212", "-")) <= 100
        for match in _GERMAN_CASE_SHARE.finditer(text)
    )
