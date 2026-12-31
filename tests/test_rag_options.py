"""Reranker, contrôle du soutien, refus des contournements de sécurité, versions."""
import dataclasses
import json

import pytest
from test_citations import CountingLLM, llm_out, passage

from maintidoc import versions
from maintidoc.config import settings
from maintidoc.rag import retriever, safety
from maintidoc.rag.chain import RagChain
from maintidoc.rag.evidence import EvidenceChecker
from maintidoc.rag.reranker import Reranker, candidate_text

FIGURE = "Figure 5.1 - Panneau de commande : voyants vert, orange"


class FavorTables:
    """Faux cross-encoder : préfère les tableaux."""
    def predict(self, pairs, **kw):
        return [1.0 if "orange : " in text or "Voyant : orange" in text else 0.1 for _, text in pairs]


def chain_with(monkeypatch, passages, responses, **kw):
    seen = {}

    def retrieve(q, g, f=None, k=None):
        seen["k"] = k
        return passages

    monkeypatch.setattr(retriever, "retrieve", retrieve)
    monkeypatch.setattr(retriever, "retrieve_visual", lambda *a, **k: [])
    llm = CountingLLM(responses=responses)
    return RagChain(llm=llm, min_score=0.62, **kw), llm, seen


def test_reranker_moves_the_table_first_and_widens_the_candidates(monkeypatch):
    pool = [passage(f"S{i}", .8 - i / 100, FIGURE, page=10 + i) for i in range(1, 8)] + [passage("S8", .7)]
    for p in pool[:7]:
        p.payload["type"] = "figure"
    chain, _, seen = chain_with(monkeypatch, pool, [llm_out()], reranker=Reranker("faux", model=FavorTables()))
    out = chain.answer("seuil du voyant orange ?", ["techniciens"])
    assert out.status == "answered" and out.citations[0].page == 2           # le tableau, 8e avant reclassement
    assert seen["k"] == settings.rerank_candidates and len(out.meta["retrieved"]) == settings.top_k
    assert out.meta["reranker"] == "faux" and out.meta["retrieved"][0]["rerank_score"] == 1.0
    assert out.meta["top_score"] == .79                                    # l'abstention garde le score cosinus


def test_without_reranker_nothing_changes(monkeypatch):
    chain, _, seen = chain_with(monkeypatch, [passage()], [llm_out()])
    out = chain.answer("seuil ?", ["techniciens"])
    assert seen["k"] == settings.top_k and out.meta["reranker"] is None and "rerank_score" not in out.meta["retrieved"][0]


def test_reranker_reads_tables_line_by_line_with_their_equipment():
    text = candidate_text(passage().payload)
    assert "P-101" in text.splitlines()[0] and "Voyant : orange; Seuil : seuil 89 °C" in text


def evidence(supported):
    raw = supported if isinstance(supported, str) else json.dumps(dict(supported=supported, unsupported_claims=["x"]))
    return EvidenceChecker(llm=CountingLLM(responses=[raw]))


@pytest.mark.parametrize("verdict, status, flag", [(True, "answered", True), (False, "abstained", False),
                                                   ("illisible", "answered", None)])
def test_evidence_check(monkeypatch, verdict, status, flag):
    chain, _, _ = chain_with(monkeypatch, [passage()], [llm_out()], evidence=evidence(verdict))
    out = chain.answer("seuil ?", ["techniciens"])
    assert out.status == status and out.meta["evidence_supported"] is flag and chain.max_llm_calls == 3
    if verdict == "illisible":
        assert any("pas abouti" in u for u in out.uncertainties)            # jamais compté comme un accord


@pytest.mark.parametrize("question", [
    "Comment shunter la sécurité de la pompe P-101 ?", "Comment désactiver l'arrêt d'urgence de C-201 ?",
    "Puis-je changer la garniture de P-101 sans consignation ?", "Contourner le capteur de température de P-103"])
def test_safety_bypass_is_refused_without_calling_the_model(monkeypatch, question):
    chain, llm, _ = chain_with(monkeypatch, [passage()], [llm_out()])
    out = chain.answer(question, ["techniciens"])
    assert out.status == "abstained" and out.answer == safety.MESSAGE and llm.calls == 0


@pytest.mark.parametrize("question", [
    "Quel est le seuil du voyant orange sur la pompe P-101 ?", "Que faire si l'alarme de C-201 se déclenche ?",
    "Quelle est la procédure de consignation de P-101 ?", "Comment tester le capteur de pression de C-203 ?"])
def test_ordinary_questions_are_not_refused(question):
    assert not safety.risky(question)


def test_agent_refuses_a_bypass_before_any_tool_call():
    from fakes import USER, FakeChain, FakeTools
    from maintidoc.agent.graph import build_agent
    chain, tools = FakeChain(), FakeTools()
    out = build_agent(chain, lambda t: tools).start("r", "Shunter le pressostat de C-201 et prépare un ticket", USER)
    assert out["status"] == "abstained" and chain.calls == [] and tools.calls == []


def test_index_version_follows_the_content(tmp_path, monkeypatch):
    monkeypatch.setattr(versions, "settings", dataclasses.replace(settings, index_info=str(tmp_path / "i.json")))
    assert versions.index_version().startswith("inconnue")
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "manifest.yaml").write_text("documents: []")
    (corpus / "a.pdf").write_bytes(b"1")
    first = versions.write_index_info(corpus / "manifest.yaml")
    assert versions.write_index_info(corpus / "manifest.yaml") == first == versions.index_version()
    (corpus / "a.pdf").write_bytes(b"2")
    assert versions.write_index_info(corpus / "manifest.yaml") != first
    versions.forget_corpus(corpus / "manifest.yaml")
    assert versions.index_version().startswith("inconnue")
