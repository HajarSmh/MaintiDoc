"""Analyse de la demande par règles (déterministe, sans appel au LLM : rapide sur CPU et testable)."""
import re
import unicodedata
from dataclasses import dataclass, field

EQUIPMENT_RE = re.compile(r"\b([PC])[\s\-_]?(\d{3})\b", re.IGNORECASE)
FAMILY = {"P": "pompe", "C": "compresseur"}

HISTORY_KEYWORDS = ("historique", "interventions", "intervention precedente", "derniere intervention")
OPEN_TICKET_KEYWORDS = ("tickets ouverts", "ticket ouvert", "tickets en cours", "ticket en cours")
CREATE_TICKET_RE = re.compile(r"\b(prepar\w*|cre\w*|ouvr\w*|redig\w*|genere\w*|ajout\w*|lance\w*)\b[^.?!]{0,30}\bticket")
NO_TICKET_RE = re.compile(r"\b(pas de ticket|sans ticket|ne\s+\w+\s+pas\s+(?:de\s+|un\s+)?ticket)")
CONDITIONAL_KEYWORDS = ("si necessaire", "si besoin", "au besoin", "si utile", "si pertinent",
                        "si cela est necessaire", "si c'est necessaire", "si c est necessaire")


def _plain(text: str) -> str:
    """Minuscules sans accents, pour comparer des mots-clés."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def extract_equipment_ids(text: str) -> list[str]:
    seen: list[str] = []
    for letter, digits in EQUIPMENT_RE.findall(text):
        eq = f"{letter.upper()}-{digits}"
        if eq not in seen:
            seen.append(eq)
    return seen


@dataclass
class Intent:
    candidates: list[str] = field(default_factory=list)
    want_history: bool = False
    want_open_tickets: bool = False
    want_ticket: bool = False
    conditional: bool = False          # « si nécessaire » : le ticket n'est préparé que s'il se justifie

    @property
    def ambiguous(self) -> bool:
        return len(self.candidates) > 1

    @property
    def equipment_id(self) -> str | None:
        return self.candidates[0] if len(self.candidates) == 1 else None

    @property
    def family(self) -> str | None:
        return FAMILY.get(self.equipment_id[0]) if self.equipment_id else None


def analyze_request(question: str) -> Intent:
    plain = _plain(question)
    wants_ticket = bool(CREATE_TICKET_RE.search(plain)) and not NO_TICKET_RE.search(plain)
    return Intent(
        candidates=extract_equipment_ids(question),
        want_history=any(k in plain for k in HISTORY_KEYWORDS),
        want_open_tickets=any(k in plain for k in OPEN_TICKET_KEYWORDS),
        want_ticket=wants_ticket,
        conditional=wants_ticket and any(k in plain for k in CONDITIONAL_KEYWORDS))


SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
PHOTO_MENTION_RE = re.compile(r"\b(voici|ci-joint|ci joint|joint|jointe)\b[^.?!]*\b(photo|image|capture)\b")


def _is_instruction(sentence: str) -> bool:
    """Phrase d'action (historique, tickets) ou simple mention d'une pièce jointe : sans valeur pour la recherche."""
    plain = _plain(sentence)
    return bool(CREATE_TICKET_RE.search(plain) or PHOTO_MENTION_RE.search(plain)
                or any(k in plain for k in HISTORY_KEYWORDS + OPEN_TICKET_KEYWORDS))


def documentary_query(question: str) -> str:
    """Question utilisée pour la RECHERCHE : sans les consignes d'action, qui diluent le texte vectorisé.

    « Que signifie ce voyant ? Consulte l'historique et prépare un ticket. » -> « Que signifie ce voyant ? »
    Si rien ne reste (demande purement opérationnelle), la question d'origine est conservée.
    """
    sentences = [s.strip() for s in SENTENCE_SPLIT.split(question.strip()) if s.strip()]
    kept = [s for s in sentences if not _is_instruction(s)]
    return " ".join(kept) if kept else question.strip()
