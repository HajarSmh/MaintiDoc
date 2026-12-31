"""Rapprochement entre la question et la photo, par règles. En cas de doute : une question, jamais une supposition."""
import re
from dataclasses import dataclass, field

from ..agent.intent import FAMILY, Intent, _plain, documentary_query

PLATE_QUESTION = "Pouvez-vous photographier la plaque signalétique, ou indiquer le modèle (exemple : P-101) ?"
COLOR_RE = re.compile(r"\b(vert|orange|rouge|bleu)e?s?\b")
INDICATOR_RE = re.compile(r"\b(voyants?|temoins?|lampes?|leds?)\b")
ISSUE_LABEL = {"flou": "photo floue", "sombre": "photo trop sombre", "reflet": "reflet gênant",
               "cadrage": "cadrage incomplet", "plaque_illisible": "plaque signalétique illisible"}


@dataclass
class Merged:
    equipment_id: str | None = None
    query: str = ""
    notes: list[str] = field(default_factory=list)
    clarify: tuple[str, str] | None = None       # (message, question à poser)


def describe(obs: dict) -> str:
    """Phrase écrite par le code à partir de l'observation typée."""
    parts = []
    if obs.get("equipment_id"):
        parts.append(f"plaque lue : {obs['equipment_id']}")
    if obs.get("lit"):
        parts.append("voyant(s) allumé(s) : " + ", ".join(obs["lit"]))
    if obs.get("uncertain"):
        parts.append("état incertain : " + ", ".join(obs["uncertain"]))
    parts += [ISSUE_LABEL[i] for i in obs.get("issues", [])]
    return "Observation sur la photo, à confirmer : " + (" ; ".join(parts) if parts else "aucun élément exploitable") + "."


def merge(question: str, intent: Intent, obs: dict) -> Merged:
    query = documentary_query(question)
    plain = _plain(query)
    asked, seen = intent.equipment_id, obs.get("equipment_id")
    out = Merged(equipment_id=asked or seen, query=query, notes=[describe(obs)])

    if asked and seen and asked != seen:
        out.clarify = (f"Votre question porte sur {asked}, mais la plaque visible sur la photo indique {seen}.",
                       f"Quel est l'équipement concerné : {asked} ou {seen} ?")
        return out
    if not out.equipment_id:
        reason = "La photo n'est pas exploitable." if not obs.get("legible") else "Le modèle n'est pas lisible sur la photo."
        out.clarify = (reason, PLATE_QUESTION)
        return out

    colors, lit = set(COLOR_RE.findall(plain)), obs.get("lit", [])
    added = []
    if INDICATOR_RE.search(plain):
        if not colors:
            known = [c for c in lit if c != "autre"]
            if len(known) != 1:
                shown = ", ".join(known)
                out.clarify = (f"Plusieurs voyants sont allumés sur la photo ({shown})." if known
                               else "Aucun voyant allumé n'est identifiable avec certitude sur la photo.",
                               "Quelle est la couleur du voyant concerné ?")
                return out
            added.append(f"voyant {known[0]}")
        elif obs.get("legible") and lit and not colors & set(lit):
            out.notes.append(f"Attention : vous parlez du voyant {', '.join(sorted(colors))}, mais la photo montre "
                             f"allumé : {', '.join(lit)}.")
    if not asked:
        added.append(f"{FAMILY[seen[0]]} {seen}")
        out.notes.append(f"Équipement {seen} identifié par la photo seule : vérifiez-le avant toute action.")
    if added:
        out.query = f"{query} ({', '.join(added)})"
    return out
