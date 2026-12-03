import re
import uuid
from typing import Literal

from pydantic import BaseModel, Field


_SEPARATOR = re.compile(r"^:?-{2,}:?$")


def linearize_table(markdown: str) -> str:
    """Tableau markdown -> une ligne par rangée ("colonne : valeur; ..."), plus lisible pour un embedding."""
    rows = []
    for line in markdown.splitlines():
        if not line.strip().startswith("|"):
            continue
        cells = [c.strip().replace("<br>", " ") for c in line.strip().strip("|").split("|")]
        if all(_SEPARATOR.match(c) or not c for c in cells):
            continue
        rows.append(cells)
    if len(rows) < 2:
        return markdown
    header, body = rows[0], rows[1:]
    return "\n".join("; ".join(f"{h} : {c}" for h, c in zip(header, row)) for row in body)


class DocumentMeta(BaseModel):
    """Entrée du manifest.yaml."""
    file: str
    document_id: str
    version: str
    equipment_family: str
    access_groups: list[str] = Field(min_length=1)


class Element(BaseModel):
    """Unité indexée et citable (passage, tableau, figure, page OCR)."""
    element_id: str                      # ex. "table_18_1"
    document_id: str
    document_version: str
    page: int                            # 1-indexée
    type: Literal["paragraph", "table", "figure", "page_ocr"]
    equipment_family: str
    access_groups: list[str]
    text: str | None = None              # texte natif, markdown de tableau, légende ou OCR
    image_uri: str | None = None         # figure ou page rendue (utile dès l'étape 2)
    doc_title: str | None = None         # titre du document (première ligne de la page 1)
    section: str | None = None           # titre de la page, pour les tableaux et figures

    @property
    def point_id(self) -> str:
        """Identifiant déterministe : ré-ingérer ne crée pas de doublons."""
        key = f"{self.document_id}:{self.document_version}:{self.element_id}"
        return str(uuid.uuid5(uuid.NAMESPACE_URL, key))

    @property
    def embed_text(self) -> str:
        """Texte vectorisé : contenu précédé d'un en-tête de contexte (titre, section, famille, page).

        Un tableau de voyants ne dit pas de quel équipement il parle ; l'en-tête le lui dit.
        Le texte stocké et cité (`text`) reste le contenu d'origine.
        """
        parts = [self.doc_title or self.document_id]
        if self.section:
            parts.append(self.section)
        parts.append(f"famille {self.equipment_family}, page {self.page}")
        body = linearize_table(self.text or "") if self.type == "table" else (self.text or "")
        return f"{' | '.join(parts)}\n{body}"


# ---------------------------------------------------------------- réponses ---
from typing import Any  # noqa: E402


class LLMOut(BaseModel):
    """Sortie brute demandée au LLM. Les sources sont des identifiants courts (S1, S2...)."""
    status: Literal["answered", "needs_clarification", "insufficient_evidence"]
    answer: str
    sources: list[str] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    clarification_question: str | None = None


class Citation(BaseModel):
    document_id: str
    document_version: str
    page: int
    element_id: str
    type: str
    excerpt: str | None = None


class AnswerOut(BaseModel):
    """Réponse validée, renvoyée par l'API."""
    status: Literal["answered", "needs_clarification", "abstained"]
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    clarification_question: str | None = None
    proposed_action: None = None          # réservé à l'étape agentique (tickets)
    meta: dict[str, Any] = Field(default_factory=dict)
