"""Identifiants d'équipement (P-101, C-205) : lecture, écriture normalisée et rattachement d'un passage à son équipement."""
import re

EQUIPMENT_RE = re.compile(r"\b([PC])[\s\-_]?(\d{3})\b", re.IGNORECASE)


def extract_equipment_ids(text: str) -> list[str]:
    seen: list[str] = []
    for letter, digits in EQUIPMENT_RE.findall(text):
        eq = f"{letter.upper()}-{digits}"
        if eq not in seen:
            seen.append(eq)
    return seen


def normalize_ids(text: str) -> str:
    """« puissance C201 » -> « puissance C-201 » : l'écriture des manuels, que la recherche reconnaît mieux."""
    return EQUIPMENT_RE.sub(lambda m: f"{m[1].upper()}-{m[2]}", text)


def about(passages: list, wanted: list[str]) -> list:
    """Passages qui concernent l'un des équipements demandés, dans le même ordre.

    Un passage qui nomme seulement d'autres équipements est écarté ; un passage général (aucun équipement nommé) n'est gardé
    que si au moins un passage concerne l'équipement demandé. Liste vide : aucun document accessible n'en parle.
    """
    kept, found = [], False
    for p in passages:
        ids = extract_equipment_ids(f"{p.payload.get('doc_title') or ''}\n{p.payload.get('text') or ''}")
        match = bool(set(ids) & set(wanted))
        found |= match
        if match or not ids:
            kept.append(p)
    return kept if found else []
