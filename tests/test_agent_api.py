"""API de l'agent : approbation liée à l'utilisateur et au contenu, modification, annulation, droits."""
import dataclasses

import httpx
import pytest
from fastapi.testclient import TestClient

from fakes import SPEC_QUESTION, FakeChain, FakeTools
from maintidoc.agent.graph import build_agent
from maintidoc.api import agent_routes, auth, main
from maintidoc.maintenance import approval


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv(approval.SECRET_ENV, "secret-de-test")
    monkeypatch.setattr(auth, "get_users", lambda: [
        dict(id="alice", token="tok-a", groups=["techniciens"], sites=["A"]),
        dict(id="bob", token="tok-b", groups=["responsables"], sites=["A", "B"])])
    agent_routes._RUNS.clear()
    tools = FakeTools()
    agent = build_agent(FakeChain(), lambda token: tools)
    main.app.dependency_overrides[agent_routes.get_agent] = lambda: agent
    main.app.dependency_overrides[agent_routes.get_tools_factory] = lambda: (lambda token: tools)
    yield TestClient(main.app), tools, agent
    main.app.dependency_overrides.clear()


def hdr(token="tok-a"):
    return {"Authorization": f"Bearer {token}"}


def ask(client, token="tok-a", question=SPEC_QUESTION):
    r = client.post("/agent/ask", json={"question": question}, headers=hdr(token))
    assert r.status_code == 200, r.text
    return r.json()


def test_every_agent_route_requires_authentication(env):
    client, _, _ = env
    for path, body in (("/agent/ask", {"question": "voyant orange P-101 ?"}),
                       ("/agent/approve", {"run_id": "x", "content_hash": "0" * 64}),
                       ("/agent/edit", {"run_id": "x", "title": "t", "description": "d"}),
                       ("/agent/cancel", {"run_id": "x"})):
        assert client.post(path, json=body).status_code == 401
        assert client.post(path, json=body, headers=hdr("mauvais")).status_code == 401
    assert client.get("/equipment/P-101/history").status_code == 401


def test_ask_returns_a_draft_awaiting_approval_and_creates_nothing(env):
    client, tools, _ = env
    out = ask(client)
    assert out["status"] == "awaiting_approval" and out["proposed_action"]["equipment_id"] == "P-101"
    assert out["answer"].startswith("Le seuil") and out["citations"][0]["page"] == 2
    assert out["history"] and out["budgets"]["mcp_calls"] == 2 and tools.created == []


def test_approval_issues_a_token_bound_to_user_and_exact_content(env):
    client, tools, _ = env
    out = ask(client)
    draft = out["proposed_action"]
    r = client.post("/agent/approve", json={"run_id": out["run_id"], "content_hash": draft["content_hash"]},
                    headers=hdr())
    assert r.status_code == 200 and r.json()["status"] == "ticket_created" and r.json()["ticket"]["ticket_id"] == 42
    (eq, title, description, token), = tools.created
    assert (eq, title, description) == ("P-101", draft["title"], draft["description"])
    chash = approval.content_hash(eq, title, description)
    assert approval.verify_token(token, "alice", eq, chash)["sub"] == "alice"
    for wrong in (lambda: approval.verify_token(token, "bob", eq, chash),
                  lambda: approval.verify_token(token, "alice", eq, approval.content_hash(eq, "autre", description))):
        with pytest.raises(approval.ApprovalError):
            wrong()
    assert token not in r.text                                           # le jeton n'est jamais renvoyé au client


def test_approving_a_stale_or_wrong_hash_is_refused_and_keeps_the_draft_pending(env):
    client, tools, _ = env
    out = ask(client)
    bad = client.post("/agent/approve", json={"run_id": out["run_id"], "content_hash": "0" * 64}, headers=hdr())
    assert bad.status_code == 409 and tools.created == []
    good = client.post("/agent/approve", json={"run_id": out["run_id"],
                                               "content_hash": out["proposed_action"]["content_hash"]}, headers=hdr())
    assert good.status_code == 200


def test_a_draft_can_be_approved_only_once(env):
    client, tools, _ = env
    out = ask(client)
    body = {"run_id": out["run_id"], "content_hash": out["proposed_action"]["content_hash"]}
    assert client.post("/agent/approve", json=body, headers=hdr()).status_code == 200
    assert client.post("/agent/approve", json=body, headers=hdr()).status_code == 409
    assert len(tools.created) == 1


def test_another_user_cannot_approve_cancel_or_edit_my_draft(env):
    client, tools, _ = env
    out = ask(client)
    run_id, chash = out["run_id"], out["proposed_action"]["content_hash"]
    assert client.post("/agent/approve", json={"run_id": run_id, "content_hash": chash}, headers=hdr("tok-b")).status_code == 404
    assert client.post("/agent/cancel", json={"run_id": run_id}, headers=hdr("tok-b")).status_code == 404
    assert client.post("/agent/edit", json={"run_id": run_id, "title": "t", "description": "d"},
                       headers=hdr("tok-b")).status_code == 404
    assert tools.created == []
    assert client.post("/agent/approve", json={"run_id": run_id, "content_hash": chash}, headers=hdr()).status_code == 200


def test_edit_invalidates_the_previous_hash(env):
    client, tools, _ = env
    out = ask(client)
    old = out["proposed_action"]["content_hash"]
    r = client.post("/agent/edit", json={"run_id": out["run_id"], "title": "[P-101] Corrigé", "description": "Texte relu"},
                    headers=hdr())
    new = r.json()["proposed_action"]
    assert r.status_code == 200 and r.json()["status"] == "awaiting_approval" and new["content_hash"] != old
    stale = client.post("/agent/approve", json={"run_id": out["run_id"], "content_hash": old}, headers=hdr())
    assert stale.status_code == 409 and tools.created == []
    ok = client.post("/agent/approve", json={"run_id": out["run_id"], "content_hash": new["content_hash"]}, headers=hdr())
    assert ok.status_code == 200 and tools.created[0][1:3] == ("[P-101] Corrigé", "Texte relu")


def test_cancel_then_approve_is_refused(env):
    client, tools, _ = env
    out = ask(client)
    c = client.post("/agent/cancel", json={"run_id": out["run_id"]}, headers=hdr())
    assert c.json()["status"] == "cancelled"
    late = client.post("/agent/approve", json={"run_id": out["run_id"],
                                               "content_hash": out["proposed_action"]["content_hash"]}, headers=hdr())
    assert late.status_code == 409 and tools.created == []


def test_expired_proposal_is_refused(env, monkeypatch):
    client, tools, _ = env
    out = ask(client)
    monkeypatch.setattr(agent_routes, "settings", dataclasses.replace(agent_routes.settings, approval_ttl_s=-1))
    r = client.post("/agent/approve", json={"run_id": out["run_id"],
                                            "content_hash": out["proposed_action"]["content_hash"]}, headers=hdr())
    assert r.status_code == 410 and tools.created == []


def test_unknown_run_and_malformed_hash(env):
    client, _, _ = env
    assert client.post("/agent/approve", json={"run_id": "inconnu", "content_hash": "0" * 64}, headers=hdr()).status_code == 404
    assert client.post("/agent/approve", json={"run_id": "x", "content_hash": "court"}, headers=hdr()).status_code == 422


def test_clarification_registers_nothing_to_approve(env):
    client, tools, _ = env
    out = ask(client, question="Prépare un ticket pour la pompe")
    assert out["status"] == "needs_clarification" and out["proposed_action"] is None
    assert client.post("/agent/approve", json={"run_id": out["run_id"], "content_hash": "0" * 64},
                       headers=hdr()).status_code == 404
    assert tools.calls == []


def test_llm_outage_is_a_clean_503(env):
    client, _, agent = env

    class Down:
        def start(self, *a, **k):
            raise httpx.ConnectError("refusé")

    main.app.dependency_overrides[agent_routes.get_agent] = lambda: Down()
    r = client.post("/agent/ask", json={"question": "voyant orange P-101 ?"}, headers=hdr())
    assert r.status_code == 503 and "Ollama" in r.json()["detail"]


def test_equipment_endpoints_apply_mcp_authorization(env):
    client, tools, _ = env
    ok = client.get("/equipment/P-101/history", headers=hdr())
    assert ok.status_code == 200 and ok.json()["items"]
    tools.deny = True
    assert client.get("/equipment/P-102/history", headers=hdr()).status_code == 403
    assert client.get("/equipment/P-101/tickets", headers=hdr()).status_code == 200
