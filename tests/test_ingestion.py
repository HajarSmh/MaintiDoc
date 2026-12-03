import fitz

from maintidoc.ingestion.chunk import chunk_document
from maintidoc.ingestion.extract import PageContent, extract_pdf
from maintidoc.schemas import DocumentMeta

META = DocumentMeta(file="x.pdf", document_id="doc_x", version="1.0",
                    equipment_family="pompe", access_groups=["techniciens"])


def test_table_never_split():
    big_table = "| a | b |\n|---|---|\n" + "| 1 | 2 |\n" * 400
    pages = [PageContent(page=3, paragraphs=["Intro."], tables=[big_table])]
    tables = [e for e in chunk_document(META, pages, max_chars=200) if e.type == "table"]
    assert len(tables) == 1 and tables[0].text == big_table
    assert tables[0].page == 3 and tables[0].element_id == "table_3_1"


def test_metadata_propagated_and_ids_deterministic():
    pages = [PageContent(page=1, paragraphs=["Voyant orange : température élevée."])]
    a = chunk_document(META, pages)[0]
    b = chunk_document(META, pages)[0]
    assert a.point_id == b.point_id
    assert a.access_groups == ["techniciens"] and a.document_version == "1.0"


def test_long_paragraph_is_split():
    text = "Phrase de test. " * 200
    chunks = chunk_document(META, [PageContent(page=1, paragraphs=[text])], max_chars=300)
    assert len(chunks) > 1 and all(len(c.text) <= 300 for c in chunks)


def test_extract_native_pdf(tmp_path):
    pdf = tmp_path / "t.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Le voyant orange indique une surchauffe du moteur de la pompe A.")
    doc.save(pdf)
    pages = extract_pdf(pdf, "doc_t", figures_dir=tmp_path / "figs")
    assert len(pages) == 1 and not pages[0].is_ocr
    assert "surchauffe" in " ".join(pages[0].paragraphs)


def test_embed_text_carries_document_context():
    e = chunk_document(META, [PageContent(page=2, tables=["| a |\n|---|\n| 1 |"])])[0]
    assert "doc_x" in e.embed_text and "pompe" in e.embed_text and "page 2" in e.embed_text


def test_table_embedding_is_linearized_with_title_and_section():
    md = "|Voyant|Seuil|\n|---|---|\n|orange|seuil 89 °C|\n|rouge|fuite 6 mL/min|"
    pages = [
        PageContent(page=1, paragraphs=["Manuel - pompe centrifuge P-101", "Texte d'introduction."]),
        PageContent(page=2, paragraphs=["2. Voyants du panneau P-101"], tables=[md]),
    ]
    table = next(e for e in chunk_document(META, pages) if e.type == "table")
    assert table.text == md                                   # le texte cité reste intact
    assert "pompe centrifuge P-101" in table.embed_text       # titre du document
    assert "2. Voyants du panneau P-101" in table.embed_text  # section
    assert "Voyant : orange; Seuil : seuil 89 °C" in table.embed_text
    assert "|---|" not in table.embed_text


def test_caption_is_not_mistaken_for_heading():
    from maintidoc.ingestion.chunk import page_heading
    assert page_heading(["Figure 5.1 - Panneau P-101"]) is None
    assert page_heading(["Une phrase complete qui se termine par un point."]) is None
