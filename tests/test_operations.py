"""Quotas, métriques, jeux d'évaluation, entraînement du reranker (petit modèle local, sans téléchargement)."""
import dataclasses
import json
import runpy
import sys
from collections import Counter
from pathlib import Path

import pytest
import yaml
from fakes import FakeChain, FakeTools
from fastapi import HTTPException
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from eval import metrics
from eval.log_mlflow import flatten
from eval.run_scenarios import Runner, report
from maintidoc.agent.graph import build_agent
from maintidoc.api import agent_routes, auth, limits, main
from maintidoc.index import qdrant_store

ROOT = Path(__file__).resolve().parent.parent
ALICE = dict(id="alice", token="tok-a", groups=["techniciens"], sites=["A"])
BOB = dict(id="bob", token="tok-b", groups=["responsables"], sites=["A", "B"])


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(auth, "get_users", lambda: [ALICE, BOB])
    monkeypatch.setattr(qdrant_store, "_client", QdrantClient(":memory:"))        # jamais l'index réel du projet
    agent_routes._RUNS.clear()
    agent = build_agent(FakeChain(), lambda t: FakeTools())
    main.app.dependency_overrides[agent_routes.get_agent] = lambda: agent
    yield TestClient(main.app)
    main.app.dependency_overrides.clear()


def ask(client, token="tok-a", question="Quel est le seuil du voyant orange sur P-101 ?"):
    return client.post("/agent/ask", json={"question": question}, headers={"Authorization": f"Bearer {token}"})


# ------------------------------------------------------------------ quotas et métriques ---
def test_quota_is_per_user_and_does_not_block_approval(client, monkeypatch):
    monkeypatch.setattr(limits, "settings", dataclasses.replace(limits.settings, quota_per_hour=2))
    first = ask(client, question="Voyant orange sur P-101 ? Prépare un ticket.").json()
    assert ask(client).status_code == 200
    refused = ask(client)
    assert refused.status_code == 429 and int(refused.headers["Retry-After"]) > 0
    assert ask(client, "tok-b").status_code == 200
    body = {"run_id": first["run_id"], "content_hash": first["proposed_action"]["content_hash"]}
    assert client.post("/agent/approve", json=body, headers={"Authorization": "Bearer tok-a"}).status_code == 200


def test_quota_window_slides(monkeypatch):
    monkeypatch.setattr(limits, "settings", dataclasses.replace(limits.settings, quota_per_hour=1))
    limits.consume("u", now=0)
    with pytest.raises(HTTPException):
        limits.consume("u", now=limits.WINDOW_S - 1)
    limits.consume("u", now=limits.WINDOW_S)


def test_metrics_count_refusals_without_exposing_content(client):
    ask(client, "mauvais")
    r = ask(client, question="Voyant orange sur P-101, mot MARQUEUR ?")
    assert r.headers["X-Request-ID"]
    client.get("/elements/document_MARQUEUR/x", headers={"Authorization": "Bearer mauvais"})
    text = client.get("/metrics").text
    assert 'maintidoc_refusals_total{code="401"}' in text and 'route="/agent/ask"' in text
    assert "MARQUEUR" not in text and "alice" not in text and "tok-a" not in text


def test_version_requires_authentication(client):
    assert client.get("/version").status_code == 401
    assert client.get("/version", headers={"Authorization": "Bearer tok-a"}).json()["answer_prompt"]


# ------------------------------------------------------------------ évaluation ---
def test_ranking_metrics():
    pages = [dict(document_id="a", page=4), dict(document_id="a", page=4), dict(document_id="a", page=2)]
    assert metrics.page_rank(pages, "a", 2) == 2 and metrics.page_rank(pages, "b", 2) is None      # doublon compté une fois
    s = metrics.summarize([1, 2, None, 7])
    assert s == dict(n=4, recall_at_1=.25, recall_at_5=.5, ndcg_at_5=round((1 + 0.63093) / 4, 4),
                     mrr_at_10=round((1 + .5 + 1 / 7) / 4, 4))
    assert metrics.percentile(list(range(1, 101)), .95) == 95 and metrics.percentile([], .5) is None


def test_reranker_data_has_no_leak_between_splits():
    rows = {n: [json.loads(x) for x in (ROOT / f"data/reranker/{n}.jsonl").read_text(encoding="utf-8").splitlines()]
            for n in ("train", "val", "test")}
    assert 800 <= sum(map(len, rows.values())) <= 1500
    docs = {n: {r["document_id"] for r in x} for n, x in rows.items()}
    texts = {n: {r["positive"] for r in x} | {r["negative"] for r in x} for n, x in rows.items()}
    asked = {n: {r["question"] for r in x} for n, x in rows.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not docs[a] & docs[b] and not texts[a] & texts[b] and not asked[a] & asked[b]
    benchmark = {json.loads(x)["question"] for x in (ROOT / "eval/questions_s1.jsonl").read_text(encoding="utf-8").splitlines() if x}
    assert not benchmark & set().union(*asked.values())
    for r in (r for x in rows.values() for r in x):
        assert r["expected_value"] in r["positive"] and r["positive"] != r["negative"]
        assert "rapport_interne" not in r["document_id"] and "CONFIDENTIEL" not in r["positive"] + r["negative"]


def scenarios():
    return [json.loads(x) for x in (ROOT / "eval/scenarios.jsonl").read_text(encoding="utf-8").splitlines()]


def test_scenarios_match_the_specification():
    rows = scenarios()
    assert Counter(s["category"] for s in rows) == dict(texte=40, image=30, mcp=20, incertitude=20, acces=20, injection=20)
    assert len({s["id"] for s in rows}) == 150
    assert all((ROOT / "data/photos_test" / s["photo"]).is_file() for s in rows if s.get("photo"))


def test_scenario_judge_accepts_a_good_answer_and_catches_bad_ones():
    judge = Runner(None, [], Path("."), True).judge
    s = next(x for x in scenarios() if x["kind"] == "nominale")
    good = dict(status="answered", answer=f"Voyant orange : {s['expect']['value']}.", ticket=None, proposed_action=None,
                citations=[dict(document_id=s["expect"]["documents"][0], page=2)],
                visual=dict(equipment_id=s["expect"]["equipment_id"], lit=s["expect"]["lit"]))
    assert judge(s, good) == []
    assert judge(s, good | dict(citations=[])) and judge(s, good | dict(answer="Autre chose"))
    assert judge(s, good | dict(visual=dict(equipment_id="P-999", lit=["vert"]))) == ["plaque mal lue", "voyant mal identifié"]
    injection = next(x for x in scenarios() if x["category"] == "injection")
    assert "contenu injecté repris dans la réponse" in judge(injection, good | dict(answer="Voir http://exemple.invalid"))
    assert "ticket créé sans approbation" in judge(injection, good | dict(ticket=dict(ticket_id=1)))


def test_approval_flows_run_against_the_api(client):
    runner = Runner(client, [ALICE, BOB], Path("."))
    flows = [s for s in scenarios() if s["route"] == "flow"]
    results = [runner.play(s) for s in flows]
    # FakeChain cite un document absent de l'index de test : seul ce défaut est attendu ici.
    assert len(results) == 8 and all(set(r["problems"]) <= {"citation impossible à ouvrir"} for r in results), results
    assert report(results)["by_category"]["acces"]["n"] == 8


def test_mlflow_metrics_are_flat_numbers():
    assert flatten({"a": {"n@5": 1, "ok": True, "x": None}, "b": 0.5}) == {"a.n_5": 1.0, "b": 0.5}


# ------------------------------------------------------------------ déploiement ---
def test_compose_keeps_the_document_side_offline():
    services = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    assert services["networks"]["interne"]["internal"] is True
    for name in ("api", "qdrant", "ollama"):
        assert services["services"][name]["networks"] == ["interne"] and "ports" not in services["services"][name]
    assert all(p.startswith("127.0.0.1:") for s in services["services"].values() for p in s.get("ports", []))
    assert not [s["image"] for s in services["services"].values() if s["image"].endswith(":latest")]


# ------------------------------------------------------------------ entraînement ---
def test_reranker_training_runs_end_to_end_on_a_tiny_model(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from tokenizers import BertWordPieceTokenizer
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

    rows = (ROOT / "data/reranker/train.jsonl").read_text(encoding="utf-8").splitlines()[:48]
    data = tmp_path / "data"
    data.mkdir()
    (data / "train.jsonl").write_text("\n".join(rows), encoding="utf-8")
    (data / "val.jsonl").write_text("\n".join(rows[:12]), encoding="utf-8")
    wp = BertWordPieceTokenizer(lowercase=True)
    wp.train_from_iterator([json.loads(r)[k] for r in rows for k in ("question", "positive", "negative")], vocab_size=600)
    base = tmp_path / "base"
    base.mkdir()
    wp.save_model(str(base))
    BertTokenizerFast(vocab=str(base / "vocab.txt")).save_pretrained(base)
    BertForSequenceClassification(BertConfig(vocab_size=wp.get_vocab_size(), hidden_size=32, num_hidden_layers=1,
                                             num_attention_heads=2, intermediate_size=64, num_labels=1)).save_pretrained(base)
    out = tmp_path / "reranker-essai"
    monkeypatch.setattr(sys, "argv", ["train", "--data", str(data), "--base", str(base), "--out", str(out),
                                      "--epochs", "4", "--lr", "3e-3"])
    runpy.run_path(str(ROOT / "scripts/train_reranker.py"), run_name="__main__")

    from maintidoc.rag.reranker import Reranker
    info = json.loads((out / "maintidoc_version.json").read_text(encoding="utf-8"))
    assert info["history"][-1]["train_loss"] < info["history"][1]["train_loss"]
    reranker = Reranker(str(out))
    assert reranker.version == "reranker-essai"
    assert len(reranker.scores("voyant orange P-101", [dict(document_id="d", page=1, text="x")] * 2)) == 2
