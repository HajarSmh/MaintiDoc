"""Vérifications déterministes appliquées après le LLM."""
import re

_NUM = re.compile(r"\d+(?:[.,]\d+)?")
_SID = re.compile(r"\bS\d+\b")
_LIST_MARKER = re.compile(r"(?m)^\s*\d+[.)]\s+")
_THOUSANDS = re.compile(r"(?<=\d)[ \u00a0\u202f](?=\d{3}\b)")


def _norm(n: str) -> str:
    return n.replace(",", ".")


def unsupported_numbers(answer: str, allowed_text: str) -> list[str]:
    """Nombres écrits dans la réponse mais absents des sources citées (ou de la question)."""
    cleaned = _LIST_MARKER.sub("", _SID.sub("", answer))
    allowed_text = _THOUSANDS.sub("", allowed_text)
    allowed = {_norm(n) for n in _NUM.findall(allowed_text)}
    return sorted({_norm(n) for n in _NUM.findall(_THOUSANDS.sub("", cleaned))} - allowed)


def without_page_mentions(answer: str, pages: set[int]) -> str:
    """Retire « page 3 » si la page 3 est bien citée : c'est une référence, pas une valeur technique."""
    return re.sub(r"\bp(?:age|\.)\s*(\d+)\b", lambda m: "" if int(m[1]) in pages else m[0], answer, flags=re.IGNORECASE)


def normalize_sid(raw: str) -> str | None:
    """Accepte "S1", "[S1]", "s 1", "Source 1", "source S1" ou "1" ; refuse tout le reste."""
    m = (re.search(r"\bS\s*(\d+)\b", raw, re.IGNORECASE)
         or re.search(r"\bsource\s*(\d+)\b", raw, re.IGNORECASE)
         or re.fullmatch(r"\s*\[?(\d+)\]?\s*", raw))
    return f"S{m.group(1)}" if m else None


def has_access(payload: dict, user_groups: list[str]) -> bool:
    return bool(set(payload.get("access_groups", [])) & set(user_groups))
