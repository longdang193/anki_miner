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


def _is_german(language: str | None) -> bool:
    return bool(language and language.casefold().replace("_", "-").split("-", 1)[0] == "de")


def has_impossible_case_share(text: str, language: str | None) -> bool:
    '''Return whether a narrowly identified German case frequency is outside 0-100%.'''
    if not _is_german(language):
        return False
    return any(
        not 0 <= Decimal(match["percent"].replace(",", ".").replace("\u2212", "-")) <= 100
        for match in _GERMAN_CASE_SHARE.finditer(text)
    )


# Restrict the advisory to adjacent repeated clause markers without
# intervening punctuation. This may be a genuine hesitation; never rewrite.
_REPEATED_GERMAN_CLAUSE_MARKER = re.compile(
    r"\b(wenn|weil|dass|falls|ob|obwohl|w\u00e4hrend|damit)\s+\1\b",
    re.IGNORECASE,
)


def repeated_german_clause_marker(text: str, language: str | None) -> str | None:
    if not _is_german(language):
        return None
    match = _REPEATED_GERMAN_CLAUSE_MARKER.search(text)
    return " ".join(match[0].split()) if match else None
