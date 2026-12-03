"""Découpage en éléments citables. Règle : un tableau n'est jamais coupé."""
import re

from ..config import settings
from ..schemas import DocumentMeta, Element
from .extract import CAPTION_RE, PageContent

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?;:])\s+")


def _split_long(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    parts, current = [], ""
    for sentence in _SENTENCE_SPLIT.split(text):
        if current and len(current) + len(sentence) + 1 > max_chars:
            parts.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        parts.append(current)
    return parts


def _group(paragraphs: list[str], max_chars: int) -> list[str]:
    """Regroupe les blocs courts consécutifs jusqu'à max_chars."""
    pieces = [p for para in paragraphs for p in _split_long(para, max_chars)]
    chunks, current = [], ""
    for piece in pieces:
        if current and len(current) + len(piece) + 1 > max_chars:
            chunks.append(current)
            current = piece
        else:
            current = f"{current}\n{piece}".strip()
    if current:
        chunks.append(current)
    return chunks


def page_heading(paragraphs: list[str]) -> str | None:
    """Titre de la page : premier bloc s'il est court, sans point final et qui n'est pas une légende."""
    if not paragraphs:
        return None
    first = paragraphs[0]
    if len(first) <= 100 and not first.endswith(".") and not CAPTION_RE.match(first):
        return first
    return None


def chunk_document(meta: DocumentMeta, pages: list[PageContent],
                   max_chars: int | None = None) -> list[Element]:
    max_chars = max_chars or settings.chunk_max_chars
    common = dict(
        document_id=meta.document_id,
        document_version=meta.version,
        equipment_family=meta.equipment_family,
        access_groups=meta.access_groups,
    )
    doc_title = page_heading(pages[0].paragraphs) if pages else None
    common["doc_title"] = doc_title
    elements: list[Element] = []

    for pc in pages:
        heading = page_heading(pc.paragraphs)
        kind = "page_ocr" if pc.is_ocr else "paragraph"
        prefix = "ocr" if pc.is_ocr else "para"
        for n, text in enumerate(_group(pc.paragraphs, max_chars), start=1):
            elements.append(Element(
                element_id=f"{prefix}_{pc.page}_{n}", page=pc.page, type=kind,
                text=text, image_uri=pc.page_image, **common))
        for n, md in enumerate(pc.tables, start=1):          # jamais découpé
            elements.append(Element(
                element_id=f"table_{pc.page}_{n}", page=pc.page, type="table",
                text=md, section=heading, **common))
        for n, (img, caption) in enumerate(pc.figures, start=1):
            elements.append(Element(
                element_id=f"figure_{pc.page}_{n}", page=pc.page, type="figure",
                text=caption, image_uri=img, section=heading, **common))
    return elements
