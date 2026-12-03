"""Images : indexation CLIP dans Qdrant, recherche texte->image et image->image, fusion, accès."""
import dataclasses
import io

import pymupdf
import pytest
import yaml
from fastapi.testclient import TestClient
from PIL import Image
from qdrant_client import QdrantClient

from maintidoc.api import auth, main
from maintidoc.config import settings
from maintidoc.index import clip_embedder, qdrant_store
from maintidoc.index import clip_embedder
from maintidoc.ingestion import extract, pipeline
from maintidoc.rag import retriever
from maintidoc.schemas import Element

COLORS = {"rouge": (255, 0, 0), "bleu": (0, 0, 255), "vert": (0, 255, 0)}
D = 4


def vec(rgb):
    n = sum(c * c for c in rgb) ** 0.5 or 1
    return [c / n for c in rgb] + [0.0]


def fake_text(texts, batch_size=8):
    return [vec(next((c for w, c in COLORS.items() if w in t.lower()), (1, 1, 1))) for t in texts]


def fake_images(paths):
    out = []
    for p in paths:
        with Image.open(p) as im:
            out.append(vec(im.convert("RGB").resize((1, 1)).getpixel((0, 0))))
    return out


def fake_image_bytes(data):
    return vec(clip_embedder.load_image(data).resize((1, 1)).getpixel((0, 0)))


def png(rgb, size=(120, 120)) -> bytes:
    buf = io.BytesIO(); Image.new("RGB", size, rgb).save(buf, format="PNG"); return buf.getvalue()


def make_pdf(path, color):
    doc = pymupdf.open(); page = doc.new_page()
    page.insert_text((60, 60), "Vue du panneau de commande de la pompe centrifuge", fontsize=12)
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 150, 150), False)
    pix.set_rect(pix.irect, color)
    page.insert_image(pymupdf.Rect(60, 90, 260, 290), pixmap=pix)
    page.insert_text((60, 320), "Figure 1 - Panneau de commande pompe centrifuge", fontsize=12)
    doc.save(path)


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(clip_embedder, "embed", lambda t, batch_size=8: [[1.0, 0, 0, 0, 0]] * len(t))
    monkeypatch.setattr(clip_embedder, "dim", lambda: 5)
    monkeypatch.setattr(clip_embedder, "dim", lambda: D)
    monkeypatch.setattr(clip_embedder, "embed_texts", fake_text)
    monkeypatch.setattr(clip_embedder, "embed_images", fake_images)
    monkeypatch.setattr(clip_embedder, "embed_image_bytes", fake_image_bytes)
    monkeypatch.setattr(qdrant_store, "_client", QdrantClient(":memory:"))
    monkeypatch.setattr(qdrant_store, "close", lambda: None)
    monkeypatch.setattr(extract, "settings", dataclasses.replace(settings, figures_dir=str(tmp_path / "figs")))

    corpus = tmp_path / "corpus"; corpus.mkdir()
    make_pdf(corpus / "a.pdf", (255, 0, 0)); make_pdf(corpus / "b.pdf", (0, 0, 255))
    manifest = [
        dict(file="a.pdf", document_id="manuel_a", version="1.0", equipment_family="pompe",
             access_groups=["techniciens", "responsables"]),
        dict(file="b.pdf", document_id="rapport_b", version="1.0", equipment_family="pompe",
             access_groups=["responsables"])]
    (corpus / "manifest.yaml").write_text(yaml.safe_dump({"documents": manifest}), encoding="utf-8")
    pipeline.ingest(corpus / "manifest.yaml")
    return tmp_path


def test_ingestion_indexes_figures_in_the_image_collection(env):
    pts, _ = qdrant_store.get_client().scroll(settings.image_collection, limit=10, with_payload=True)
    assert {p.payload["document_id"] for p in pts} == {"manuel_a", "rapport_b"}
    a = next(p.payload for p in pts if p.payload["document_id"] == "manuel_a")
    assert a["type"] == "figure" and a["access_groups"] == ["techniciens", "responsables"]
    assert a["image_uri"].endswith(".png") and "Figure 1" in a["text"]


def test_reingestion_does_not_duplicate_vectors(env):
    pipeline.ingest(env / "corpus" / "manifest.yaml")
    n = qdrant_store.get_client().count(settings.image_collection).count
    assert n == 2


def test_text_to_image_respects_access(env):
    tech = retriever.retrieve_visual("le panneau bleu", ["techniciens"], k=5)
    assert all(p.payload["document_id"] == "manuel_a" for p in tech)
    boss = retriever.retrieve_visual("le panneau bleu", ["responsables"], k=5)
    assert boss[0].payload["document_id"] == "rapport_b" and boss[0].modality == "image"


def test_image_to_image_finds_the_closest_and_respects_access(env):
    boss = retriever.retrieve_by_image(png((10, 10, 240)), ["responsables"])
    assert boss[0].payload["document_id"] == "rapport_b"
    tech = retriever.retrieve_by_image(png((10, 10, 240)), ["techniciens"])
    assert {p.payload["document_id"] for p in tech} == {"manuel_a"}


def test_get_element_opens_images_missing_from_text_collection(env):
    assert qdrant_store.get_element("rapport_b", "figure_1_1", ["techniciens"]) is None
    assert qdrant_store.get_element("rapport_b", "figure_1_1", ["responsables"])["type"] == "figure"


def passage(doc, eid, text="x", modality="text", score=0.5):
    return retriever.Passage(sid="", score=score, modality=modality, payload=dict(
        document_id=doc, element_id=eid, page=1, type="figure", text=text,
        access_groups=["techniciens"], document_version="1.0"))


def test_fusion_boosts_elements_found_by_both_modalities():
    text = [passage("d1", "e1"), passage("d2", "e2"), passage("d3", "e3")]
    visual = [passage("d3", "e3", modality="image"), passage("d9", "e9", modality="image")]
    fused = retriever.fuse(text, visual, k=4)
    assert [p.payload["element_id"] for p in fused][:2] == ["e3", "e1"]     # présent dans les deux : en tête
    assert fused[0].modality == "text+image" and [p.sid for p in fused] == ["S1", "S2", "S3", "S4"]
    assert len({(p.payload["document_id"], p.payload["element_id"]) for p in fused}) == len(fused)


def test_fusion_without_visual_keeps_text_ranking():
    text = [passage("d1", "e1"), passage("d2", "e2")]
    assert retriever.fuse(text, [], k=5) == text


def test_figure_without_caption_does_not_crash_prompt_building():
    from maintidoc.rag.chain import format_context
    ctx = format_context([retriever.Passage("S1", 0.4, dict(
        document_id="d", element_id="f", page=1, type="figure", text=None), "image")])
    assert "sans légende" in ctx


def test_load_image_rejects_garbage_and_huge_images(monkeypatch):
    with pytest.raises(ValueError):
        clip_embedder.load_image(b"pas une image")
    monkeypatch.setattr(clip_embedder, "settings", dataclasses.replace(settings, max_image_pixels=100))
    with pytest.raises(ValueError):
        clip_embedder.load_image(png((1, 2, 3), size=(50, 50)))


@pytest.fixture
def client(env, monkeypatch):
    monkeypatch.setattr(auth, "get_users", lambda: [
        dict(id="alice", token="tok-a", groups=["techniciens"]),
        dict(id="bob", token="tok-b", groups=["responsables"])])
    return TestClient(main.app)


def up(c, data, token, name="p.png"):
    return c.post("/search/image", files={"file": (name, data, "image/png")},
                  headers={"Authorization": f"Bearer {token}"})


def test_search_image_endpoint(client):
    assert client.post("/search/image", files={"file": ("p.png", png((0, 0, 255)), "image/png")}).status_code == 401
    ok = up(client, png((10, 10, 240)), "tok-b").json()["results"]
    assert ok[0]["document_id"] == "rapport_b"
    assert {r["document_id"] for r in up(client, png((10, 10, 240)), "tok-a").json()["results"]} == {"manuel_a"}
    assert up(client, b"pas une image", "tok-a").status_code == 400


def test_search_image_rejects_oversized_upload(client, monkeypatch):
    monkeypatch.setattr(main, "settings", dataclasses.replace(settings, max_upload_mb=0))
    assert up(client, png((1, 2, 3)), "tok-a").status_code == 413
