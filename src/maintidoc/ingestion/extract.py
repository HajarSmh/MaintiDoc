"""Extraction PDF par page avec PyMuPDF ; OCR local si la page n'a pas de texte natif."""
import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf as fitz  # PyMuPDF

from ..config import settings

CAPTION_RE = re.compile(r"^\s*(Figure|Fig\.?)\s*[\d.\-]+.*", re.IGNORECASE)
MIN_FIGURE_PX = 100


@dataclass
class PageContent:
    page: int
    paragraphs: list[str] = field(default_factory=list)   # blocs de texte (hors tableaux)
    tables: list[str] = field(default_factory=list)       # tableaux en markdown
    figures: list[tuple[str, str | None]] = field(default_factory=list)  # (image_path, légende)
    is_ocr: bool = False
    page_image: str | None = None                         # rendu de la page (pages OCR)


def _ocr_page(page: "fitz.Page", lang: str) -> str:
    import pytesseract
    from PIL import Image

    pix = page.get_pixmap(dpi=300)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    return pytesseract.image_to_string(img, lang=lang)


def _clean(text: str) -> str:
    return re.sub(r"[ \t]+", " ", text.replace("\n", " ")).strip()


def extract_pdf(path: Path, document_id: str, figures_dir: Path | None = None) -> list[PageContent]:
    figures_dir = (figures_dir or Path(settings.figures_dir)) / document_id
    figures_dir.mkdir(parents=True, exist_ok=True)
    pages: list[PageContent] = []

    with fitz.open(path) as doc:
        for number, page in enumerate(doc, start=1):
            pc = PageContent(page=number)

            # Tableaux d'abord : leurs zones sont exclues du texte courant.
            table_rects, tables_md = [], []
            for t in page.find_tables().tables:
                md = t.to_markdown().strip()
                if md:
                    table_rects.append(fitz.Rect(t.bbox))
                    tables_md.append(md)
            pc.tables = tables_md

            blocks = [b for b in page.get_text("blocks") if b[6] == 0]  # 0 = texte
            kept = [b for b in blocks
                    if not any(fitz.Rect(b[:4]).intersects(r) for r in table_rects)]
            native = "\n".join(b[4] for b in kept).strip()

            if len(native) < settings.min_native_chars and not tables_md:
                # Page scannée : OCR + rendu de la page pour le VLM plus tard.
                pc.is_ocr = True
                try:
                    ocr_text = _ocr_page(page, settings.ocr_lang)
                except Exception as exc:  # Tesseract absent ou langue manquante
                    print(f"[avertissement] OCR impossible page {number} de {document_id} : {exc}")
                    ocr_text = ""
                pc.paragraphs = [_clean(p) for p in re.split(r"\n\s*\n", ocr_text) if p.strip()]
                img_path = figures_dir / f"page_{number}.png"
                page.get_pixmap(dpi=150).save(img_path)
                pc.page_image = str(img_path)
            else:
                pc.paragraphs = [_clean(b[4]) for b in kept if b[4].strip()]
                captions = [p for p in pc.paragraphs if CAPTION_RE.match(p)]
                # Les légendes restent aussi dans les paragraphes (utiles à la recherche).
                for n, img in enumerate(page.get_images(full=True), start=1):
                    pix = fitz.Pixmap(doc, img[0])
                    if pix.width < MIN_FIGURE_PX or pix.height < MIN_FIGURE_PX:
                        continue
                    if pix.n - pix.alpha >= 4:           # CMYK -> RGB
                        pix = fitz.Pixmap(fitz.csRGB, pix)
                    out = figures_dir / f"figure_{number}_{n}.png"
                    pix.save(out)
                    caption = captions[n - 1] if n - 1 < len(captions) else None  # heuristique
                    pc.figures.append((str(out), caption))

            pages.append(pc)
    return pages
