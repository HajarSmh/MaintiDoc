"""API : authentification, filtrage par groupe, ouverture des éléments et des images."""
import hashlib
import json
import math
import re

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from qdrant_client import QdrantClient

from maintidoc.api import auth, main
from maintidoc.index import embedder, qdrant_store
from maintidoc.rag.chain import RagChain
from maintidoc.schemas import Element

D = 256


def fake_embed(texts, batch_size=8):
    out = []
    for t in texts:
        v = [0.0] * D
        for w in re.findall(r"\w+", t.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % D] += 1
        n = math.sqrt(sum(x * x for x in v)) or 1
        out.append([x / n for x in v])
    return out


def elem(doc, eid, text, groups, image=None, page=1):
    return Element(element_id=eid, document_id=doc, document_version="1.0", page=page, type="paragraph",
                   equipment_family="pompe", access_groups=groups, text=text, image_uri=image)


@pytest.fixture
def client(tmp_path, monkeypatch):
    fig_dir = tmp_path / "figures"; fig_dir.mkdir()
    (fig_dir / "ok.png").write_bytes(b"\x89PNG-test")
    (tmp_path / "secret.png").write_bytes(b"outside")

    monkeypatch.setattr(embedder, "embed", fake_embed)
    monkeypatch.setattr(embedder, "dim", lambda: D)
    monkeypatch.setattr(qdrant_store, "_client", QdrantClient(":memory:"))
    qdrant_store.ensure_collection(D)
    elements = [
        elem("manuel_public", "para_1_1", "Le voyant orange indique une surchauffe du moteur.",
             ["techniciens", "responsables"], image=str(fig_dir / "ok.png")),
        elem("rapport_secret", "para_1_1", "Rapport confidentiel : la panne coute 4200 EUR.",
             ["responsables"], image=str(fig_dir / "ok.png")),
        elem("rapport_secret", "para_1_2", "Image hors dossier autorise.", ["responsables"],
             image=str(tmp_path / "secret.png")),
    ]
    qdrant_store.upsert(elements, fake_embed([e.embed_text for e in elements]))

    monkeypatch.setattr(auth, "get_users", lambda: [
        dict(id="alice", token="tok-a", groups=["techniciens"]),
        dict(id="bob", token="tok-b", groups=["responsables"])])
    monkeypatch.setattr(main, "figures_root", lambda: fig_dir.resolve())
    answer = json.dumps(dict(status="answered", answer="Voir la source.", sources=["S1"]))
    chain = RagChain(llm=FakeListChatModel(responses=[answer]), min_score=0.0)
    main.app.dependency_overrides[main.get_chain] = lambda: chain
    yield TestClient(main.app)
    main.app.dependency_overrides.clear()


def hdr(token):
    return {"Authorization": f"Bearer {token}"}


def test_ask_requires_valid_token(client):
    body = {"question": "voyant orange ?"}
    assert client.post("/ask", json=body).status_code == 401
    assert client.post("/ask", json=body, headers=hdr("mauvais")).status_code == 401


def test_technician_never_retrieves_restricted_document(client):
    r = client.post("/ask", json={"question": "Rapport confidentiel panne cout EUR"}, headers=hdr("tok-a"))
    assert r.status_code == 200
    docs = {x["document_id"] for x in r.json()["meta"]["retrieved"]}
    assert "rapport_secret" not in docs and "manuel_public" in docs


def test_manager_can_retrieve_restricted_document(client):
    r = client.post("/ask", json={"question": "Rapport confidentiel panne cout EUR"}, headers=hdr("tok-b"))
    assert "rapport_secret" in {x["document_id"] for x in r.json()["meta"]["retrieved"]}


def test_groups_cannot_be_supplied_by_the_client(client):
    r = client.post("/ask", json={"question": "Rapport confidentiel panne cout EUR", "groups": ["responsables"]},
                    headers=hdr("tok-a"))
    assert "rapport_secret" not in {x["document_id"] for x in r.json()["meta"]["retrieved"]}


def test_open_element_is_access_controlled(client):
    assert client.get("/elements/rapport_secret/para_1_1", headers=hdr("tok-a")).status_code == 404
    ok = client.get("/elements/rapport_secret/para_1_1", headers=hdr("tok-b"))
    assert ok.status_code == 200 and "4200" in ok.json()["text"]
    assert client.get("/elements/inexistant/x", headers=hdr("tok-b")).status_code == 404   # même réponse


def test_image_is_access_controlled(client):
    assert client.get("/elements/rapport_secret/para_1_1/image", headers=hdr("tok-a")).status_code == 404
    assert client.get("/elements/rapport_secret/para_1_1/image", headers=hdr("tok-b")).status_code == 200
    assert client.get("/elements/manuel_public/para_1_1/image", headers=hdr("tok-a")).status_code == 200


def test_image_outside_figures_dir_is_refused(client):
    assert client.get("/elements/rapport_secret/para_1_2/image", headers=hdr("tok-b")).status_code == 404
