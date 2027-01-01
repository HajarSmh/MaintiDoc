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


# ------------------------------------------------------------ équipement nommé dans la question ---
def other(sid, score, model):
    p = passage(sid, score, doc=f"manuel_pompe_{model.lower().replace('-', '')}")
    p.payload["doc_title"] = f"Manuel - pompe {model}"
    return p


def test_named_equipment_lowers_the_threshold_and_drops_neighbours(monkeypatch):
    chain, llm, seen = chain_with(monkeypatch, [other("S1", .60, "P-102"), passage("S2", .55)], [llm_out(sources=["S2"])])
    out = chain.answer("seuil orange P101", ["techniciens"])
    assert out.status == "answered" and llm.calls == 1 and out.meta["min_score"] == settings.min_score_equipment
    assert {r["document_id"] for r in out.meta["retrieved"]} == {"manuel_pompe_p101"}
    assert seen["k"] == settings.equipment_candidates


def test_unknown_equipment_abstains_without_calling_the_model(monkeypatch):
    chain, llm, _ = chain_with(monkeypatch, [passage("S1", .90)], [llm_out()])
    out = chain.answer("Quel est le seuil du voyant orange sur P-125 ?", ["techniciens"])
    assert out.status == "abstained" and "P-125" in out.answer and llm.calls == 0 and not out.citations


@pytest.mark.parametrize("question, score", [("Quel est le seuil du voyant orange ?", .60), ("Seuil de P-101 ?", .45)])
def test_low_scores_still_abstain(monkeypatch, question, score):
    chain, llm, _ = chain_with(monkeypatch, [passage("S1", score)], [llm_out()])
    assert chain.answer(question, ["techniciens"]).status == "abstained" and llm.calls == 0


def test_equipment_helpers():
    from maintidoc import equipment
    assert equipment.normalize_ids("filtre c201 et p 101") == "filtre C-201 et P-101"
    general = passage("S3", .5, text="Consignation obligatoire")
    general.payload["doc_title"] = "Consignes générales"
    assert equipment.about([general], ["P-101"]) == []
    assert [p.sid for p in equipment.about([passage(), other("S2", .7, "P-102"), general], ["P-101"])] == ["S1", "S3"]


def test_identified_equipment_uses_the_schema_without_clarification(monkeypatch):
    from maintidoc.rag import llm as llm_mod
    from maintidoc.rag.chain import NAMED_SCHEMA
    made = {}

    def fake(schema=None):
        made[schema is NAMED_SCHEMA] = CountingLLM(responses=[llm_out()])
        return made[schema is NAMED_SCHEMA]

    monkeypatch.setattr(llm_mod, "make_llm", fake)
    monkeypatch.setattr(retriever, "retrieve", lambda *a, **k: [passage()])
    monkeypatch.setattr(retriever, "retrieve_visual", lambda *a, **k: [])
    chain = RagChain(min_score=0.62)
    chain.answer("Seuil de P-101 ?", ["techniciens"])
    assert (made[True].calls, made[False].calls) == (1, 0)
    chain.answer("Seuil du voyant ?", ["techniciens"])
    assert (made[True].calls, made[False].calls) == (1, 1)
    assert "needs_clarification" not in NAMED_SCHEMA["properties"]["status"]["enum"]
    assert "needs_clarification" in json.dumps(llm_mod.strict_schema())


def figure(sid="S1"):
    return passage(sid, .8, FIGURE, page=4)


def test_value_read_in_an_uncited_passage_adds_that_source(monkeypatch):
    chain, _, _ = chain_with(monkeypatch, [figure(), passage("S2", .7)], [llm_out(sources=["S1"])])
    out = chain.answer("Que signifie le voyant orange sur P-101 ?", ["techniciens"])
    assert out.status == "answered" and [c.page for c in out.citations] == [4, 2] and out.meta["added_sources"] == ["S2"]


def test_value_absent_everywhere_or_from_another_equipment_is_still_rejected(monkeypatch):
    for extra in (figure("S2"), other("S2", .7, "P-102")):
        chain, _, _ = chain_with(monkeypatch, [figure(), extra], [llm_out(sources=["S1"])])
        out = chain.answer("Que signifie le voyant orange sur P-101 ?", ["techniciens"])
        assert out.status == "abstained" and not out.citations


@pytest.mark.parametrize("page, status", [(2, "answered"), (7, "abstained")])
def test_page_of_a_cited_source_is_not_an_invented_value(monkeypatch, page, status):
    chain, _, _ = chain_with(monkeypatch, [passage()], [llm_out(answer=f"Le seuil est de 89 °C, page {page}.")])
    assert chain.answer("Seuil de P-101 ?", ["techniciens"]).status == status


def test_other_document_on_the_same_equipment_is_announced(monkeypatch):
    bulletin = passage("S2", .7, "Voyant orange : seuil 58 °C", doc="bulletin_pompe_p101", page=1)
    chain, _, _ = chain_with(monkeypatch, [passage(), bulletin], [llm_out()])
    out = chain.answer("Seuil de P-101 ?", ["techniciens"])
    assert out.status == "answered" and any("bulletin_pompe_p101 (page 1)" in u for u in out.uncertainties)
    bulletin.payload["access_groups"] = ["responsables"]
    assert not chain.answer("Seuil de P-101 ?", ["techniciens"]).uncertainties
