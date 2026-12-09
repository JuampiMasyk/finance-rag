"""Text normalisation shared by indexing and querying.

Both sides must go through the same functions, otherwise a query for "Q3" would
never meet a document that says "third quarter".
"""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    """a about after all also an and any are as at be been before but by can could did do does done for
    from had has have how if in into is it its many may more most much must no not of off on one only or
    other our out over per shall should so some such than that the their them then there these they this
    those to under up was we were what when where which who whom why will with within would you your
    company""".split()
)

# Rewrites applied to documents and queries alike.
_QUARTERS = {"q1": "first", "q2": "second", "q3": "third", "q4": "fourth"}

# Query side only: words people use -> words the finance documents use.
SYNONYMS = {
    "sell": ["revenue"],
    "sold": ["revenue"],
    "sales": ["revenue"],
    "turnover": ["revenue"],
    "profit": ["net", "income"],
    "earnings": ["net", "income"],
    "earn": ["net", "income"],
    "employees": ["headcount"],
    "staff": ["headcount"],
    "people": ["headcount"],
    "supplier": ["vendor"],
    "suppliers": ["vendor"],
    "bill": ["invoice"],
    "bills": ["invoice"],
    "sign": ["approve"],
    "authorize": ["approve"],
    "authorise": ["approve"],
    "money": ["cash"],
    "liquidity": ["cash"],
    "trip": ["travel"],
    "plane": ["flight"],
    "hotel": ["lodging"],
    "currency": ["fx"],
    "yearly": ["annual"],
    "limit": ["cap", "limit"],
    "maximum": ["up", "cap"],
    "deadline": ["within"],
    "hold": ["balance"],
    "holds": ["balance"],
    "terms": ["paid"],
    "largest": ["above"],
    "biggest": ["above"],
}

_TOKEN = re.compile(r"q[1-4]\b|[a-z]+|\d+(?:\.\d+)?")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def stem(token: str) -> str:
    """Tiny suffix stripper: enough to join payment/payments and approve/approved/approval."""
    if token.isdigit() or len(token) <= 4:
        return token
    for suffix in ("ments", "ment", "als", "al", "ing", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            token = token[: -len(suffix)]
            break
    if token.endswith("e") and len(token) > 4:
        token = token[:-1]
    return token


def tokenize(text: str, *, expand: bool = False) -> list[str]:
    """Lowercase, split, drop stopwords, stem. With ``expand`` it also adds query synonyms."""
    out: list[str] = []
    for raw in _TOKEN.findall(text.lower().replace(",", "")):
        if raw in _QUARTERS:
            out.extend([raw, _QUARTERS[raw], "quarter"])
            continue
        if raw in STOPWORDS:
            continue
        out.append(stem(raw))
        if expand:
            out.extend(stem(s) for s in SYNONYMS.get(raw, ()))
    return out


def query_terms(text: str) -> dict[str, set[str]]:
    """Each content term of a query with the alternatives that also count as a match."""
    out: dict[str, set[str]] = {}
    for raw in _TOKEN.findall(text.lower().replace(",", "")):
        if raw in STOPWORDS:
            continue
        if raw in _QUARTERS:
            out.setdefault(raw, set()).update({raw, _QUARTERS[raw]})
            continue
        key = stem(raw)
        out.setdefault(key, {key}).update(stem(s) for s in SYNONYMS.get(raw, ()))
    return out


_NUMBER = re.compile(r"(?<![A-Za-z])\d[\d,.]*\d|(?<![A-Za-z])\d")
_NAME = re.compile(r"(?<!^)(?<![.?!] )\b[A-Z][a-z]+\b")


def required_terms(question: str) -> set[str]:
    """Terms a passage must contain to be about the same thing: numbers and proper names.

    "Revenue in 2023" and "revenue in 2025" share every word but one, and that one decides
    whether a passage answers the question. The same goes for a vendor name.
    """
    numbers = {n.replace(",", "") for n in _NUMBER.findall(question)}
    names = {stem(n.lower()) for n in _NAME.findall(question) if n.lower() not in STOPWORDS}
    return numbers | names


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE.split(text.strip()) if s.strip()]
