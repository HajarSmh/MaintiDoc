"""Brouillon de ticket : rédigé par le LLM, validé par le code, avec un repli déterministe.

Principes (chacun répond à un défaut observé ou à un risque identifié) :
- Le LLM ne reçoit NI l'historique NI les tickets : il en a tiré une affirmation fausse (« aucune intervention depuis
  [la date la plus ancienne] »). Le code ajoute lui-même ces faits, de façon déterministe.
- Il ne reçoit que la partie documentaire de la demande, pas les consignes d'action.
- Le LLM ne choisit NI l'équipement NI les références : le code les impose.
- Un brouillon avec une adresse web, un e-mail, un nombre ou un sujet (interventions, historique, tickets) absents des
  éléments fournis est refusé et remplacé par un modèle déterministe.
"""
import json
import re
from pathlib import Path

from pydantic import BaseModel, ValidationError

from ..config import settings
from ..maintenance import approval
from ..rag.chain import _extract_json
from ..rag.citations import unsupported_numbers
from .intent import documentary_query

PROMPT_NAME = "ticket_draft_v2"
URL_OR_EMAIL = re.compile(r"(https?://|www\.)\S+|\b[\w.+-]+@[\w-]+\.[\w.-]+", re.IGNORECASE)
UNSEEN_TOPICS = re.compile(r"\b(interventions?|historiques?|tickets?)\b", re.IGNORECASE)
TITLE_MAX, DESCRIPTION_MAX = 120, 2000


class TicketText(BaseModel):
    title: str
    description: str


def ticket_text_schema() -> dict:
    schema = TicketText.model_json_schema()
    schema["required"] = list(schema["properties"])      # tous les champs obligatoires (voir rag/llm.py)
    return schema


def make_draft_chain():
    """Chaîne LangChain : prompt versionné -> Ollama (sortie JSON contrainte) -> texte."""
    import yaml
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate

    from ..rag.llm import make_llm

    cfg = yaml.safe_load((Path(settings.prompts_dir) / f"{PROMPT_NAME}.yaml").read_text(encoding="utf-8"))
    prompt = ChatPromptTemplate.from_messages([("system", cfg["system"]), ("human", cfg["user"])])
    return prompt | make_llm(ticket_text_schema()) | StrOutputParser()


# ----------------------------------------------------------------- contenu ---
def _safe(text: str) -> str:
    return str(text).replace("<", "&lt;")


def _source_lines(citations: list[dict]) -> list[str]:
    return [f"- {c['document_id']}, page {c['page']} ({c['element_id']})" for c in citations]


def facts_lines(history: list[dict] | None, open_tickets: list[dict] | None) -> list[str]:
    """Faits d'exploitation écrits par le code (jamais par le modèle) : comptes et date, sans texte libre."""
    lines = []
    if history:
        lines.append(f"Historique consulté : {len(history)} intervention(s), la plus récente le {history[0]['date']}.")
    if open_tickets:
        lines.append("Tickets déjà ouverts : " + ", ".join(f"#{t['id']}" for t in open_tickets) + ".")
    return lines


def make_draft(equipment_id: str, title: str, description: str, sources: list[dict]) -> dict:
    title = approval.normalize(title).replace("\n", " ")[:TITLE_MAX]
    description = approval.normalize(description)[:DESCRIPTION_MAX]
    return {"equipment_id": equipment_id, "title": title, "description": description, "sources": sources,
            "content_hash": approval.content_hash(equipment_id, title, description)}


def _assemble(body: str, history, open_tickets, citations: list[dict], observation: str | None = None) -> str:
    """Corps rédigé + observation photo + faits d'exploitation + sources, le tout limité à DESCRIPTION_MAX."""
    blocks = [observation] if observation else []
    facts = facts_lines(history, open_tickets)
    if facts:
        blocks.append("\n".join(facts))
    if citations:
        blocks.append("Sources documentaires :\n" + "\n".join(_source_lines(citations)))
    tail = ("\n\n" + "\n\n".join(blocks)) if blocks else ""
    return body[:DESCRIPTION_MAX - len(tail)].rstrip() + tail


def template_draft(equipment_id, question, answer, citations, history, open_tickets, observation=None) -> dict:
    """Brouillon déterministe : uniquement des données maîtrisées (demande, réponse vérifiée, comptes, dates)."""
    short = re.sub(r"\s+", " ", documentary_query(question)).strip()[:80]
    lines = [f"Demande de l'utilisateur : {re.sub(chr(10), ' ', question).strip()}"]
    if answer and answer.get("status") == "answered":
        lines.append(f"Réponse documentaire : {answer['answer']}")
    else:
        lines.append("Aucune source documentaire suffisante n'a été trouvée pour cette demande.")
    return make_draft(equipment_id, f"[{equipment_id}] {short}",
                      _assemble("\n".join(lines), history, open_tickets, citations, observation), citations)


def _validated_llm_draft(raw: str, equipment_id, allowed_text: str, citations, history, open_tickets,
                         observation=None) -> dict | None:
    try:
        text = TicketText.model_validate_json(_extract_json(raw))
    except (ValidationError, json.JSONDecodeError):
        return None
    title, description = approval.normalize(text.title).replace("\n", " "), approval.normalize(text.description)
    if not title or not description or len(title) > TITLE_MAX or len(description) > DESCRIPTION_MAX:
        return None
    combined = f"{title} {description}"
    if URL_OR_EMAIL.search(combined) or unsupported_numbers(combined, allowed_text):
        return None
    # Un sujet que le modèle n'a pas reçu (interventions, historique, tickets) ne peut être qu'une invention.
    if any(m.group(0).lower() not in allowed_text.lower() for m in UNSEEN_TOPICS.finditer(combined)):
        return None
    if not title.startswith(f"[{equipment_id}]"):
        title = f"[{equipment_id}] {title}"
    return make_draft(equipment_id, title, _assemble(description, history, open_tickets, citations, observation),
                      citations)


def build_draft(draft_chain, equipment_id, question, answer, history, open_tickets,
                observation: str | None = None) -> tuple[dict, bool]:
    """Retourne (brouillon, un appel au LLM a-t-il été tenté). L'observation photo est ajoutée par le code."""
    citations = [{"document_id": c["document_id"], "page": c["page"], "element_id": c["element_id"]}
                 for c in (answer or {}).get("citations", [])]
    fallback = template_draft(equipment_id, question, answer, citations, history, open_tickets, observation)
    if draft_chain is None:
        return fallback, False
    doc_question = documentary_query(question)
    answer_text = answer["answer"] if answer and answer.get("status") == "answered" else "(aucune réponse établie)"
    try:
        raw = draft_chain.invoke({"equipment_id": equipment_id, "question": _safe(doc_question),
                                  "answer": _safe(answer_text)})
    except Exception:       # modèle indisponible, délai... : le brouillon déterministe suffit
        return fallback, True
    allowed = " ".join([doc_question, answer_text, equipment_id]
                       + [f"{c['document_id']} {c['page']} {c['element_id']}" for c in citations])
    return _validated_llm_draft(raw, equipment_id, allowed, citations, history, open_tickets, observation) or fallback, True
