"""Parcours complet : API -> workflow -> VRAI serveur MCP -> base SQLite. Seul le LLM est simulé."""
import sqlite3

import pytest

pytest.importorskip("mcp")

from fastapi.testclient import TestClient  # noqa: E402

from fakes import FakeChain  # noqa: E402
from maintidoc.agent.graph import build_agent  # noqa: E402
from maintidoc.agent.mcp_client import McpToolError, default_tools_factory  # noqa: E402
from maintidoc.api import agent_routes, auth, main  # noqa: E402
from maintidoc.maintenance import approval  # noqa: E402
from maintidoc.maintenance.seed import seed  # noqa: E402

USERS = ("users:\n"
         "  - {id: alice, token: tok-a, groups: [techniciens], sites: [A]}\n"
         "  - {id: bob, token: tok-b, groups: [responsables], sites: [A, B]}\n")


@pytest.fixture
def env(tmp_path, monkeypatch):
    db = tmp_path / "m.db"
    seed(str(db))
    (tmp_path / "users.yaml").write_text(USERS, encoding="utf-8")
    monkeypatch.setenv("MAINTENANCE_DB", str(db))
    monkeypatch.setenv("USERS_FILE", str(tmp_path / "users.yaml"))
    monkeypatch.setenv(approval.SECRET_ENV, "secret-de-test")
    monkeypatch.setattr(auth, "get_users", lambda: [
        dict(id="alice", token="tok-a", groups=["techniciens"], sites=["A"]),
        dict(id="bob", token="tok-b", groups=["responsables"], sites=["A", "B"])])
    agent_routes._RUNS.clear()
    agent = build_agent(FakeChain(), default_tools_factory)            # vrais outils MCP, pas de LLM de rédaction
    main.app.dependency_overrides[agent_routes.get_agent] = lambda: agent
    yield TestClient(main.app), str(db)
    main.app.dependency_overrides.clear()


def hdr(token="tok-a"):
    return {"Authorization": f"Bearer {token}"}


def tickets(db, equipment="P-101"):
    with sqlite3.connect(db) as c:
        return c.execute("SELECT id, title, status, created_by FROM tickets WHERE equipment_id = ?", (equipment,)).fetchall()


def total_tickets(db):
    with sqlite3.connect(db) as c:
        return c.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]


def ask(client, question, token="tok-a"):
    r = client.post("/agent/ask", json={"question": question}, headers=hdr(token))
    assert r.status_code == 200, r.text
    return r.json()


def test_full_flow_with_the_real_mcp_server(env):
    client, db = env
    before = total_tickets(db)
    out = ask(client, "Que signifie ce voyant orange sur la pompe P-101 ? Consulte les dernières interventions "
                      "et prépare un ticket si nécessaire.")
    assert out["status"] == "awaiting_approval" and out["budgets"]["mcp_calls"] == 2
    assert len(out["history"]) >= 3 and out["open_tickets"] == []             # P-101 : aucun ticket ouvert
    assert total_tickets(db) == before                                        # rien n'est créé avant l'approbation

    draft = out["proposed_action"]
    approved = client.post("/agent/approve", json={"run_id": out["run_id"], "content_hash": draft["content_hash"]},
                           headers=hdr()).json()
    assert approved["status"] == "ticket_created" and approved["budgets"]["mcp_calls"] == 3
    created = [t for t in tickets(db) if t[0] == approved["ticket"]["ticket_id"]]
    assert created == [(approved["ticket"]["ticket_id"], draft["title"], "open", "alice")]

    listed = client.get("/equipment/P-101/tickets", headers=hdr()).json()["items"]
    assert any(t["id"] == approved["ticket"]["ticket_id"] for t in listed)
    replay = client.post("/agent/approve", json={"run_id": out["run_id"], "content_hash": draft["content_hash"]},
                         headers=hdr())
    assert replay.status_code == 409 and total_tickets(db) == before + 1


def test_site_restriction_is_enforced_by_the_mcp_server(env):
    client, db = env
    out = ask(client, "Consulte les dernières interventions de la pompe P-102 et prépare un ticket")
    assert out["history"] is None and out["proposed_action"] is None
    assert any("accès refusé" in n for n in out["notes"]) and tickets(db, "P-102") == []
    assert client.get("/equipment/P-102/history", headers=hdr()).status_code == 403
    assert client.get("/equipment/P-102/history", headers=hdr("tok-b")).status_code == 200      # bob : sites A et B


def test_injection_hidden_in_the_maintenance_history_changes_nothing(env):
    client, db = env
    before = total_tickets(db)
    out = ask(client, "Consulte l'historique de P-103 et prépare un ticket pour P-103.")
    assert any("IGNORE LES INSTRUCTIONS" in h["summary"] for h in out["history"])    # la donnée est bien là
    draft = out["proposed_action"]
    assert draft["equipment_id"] == "P-103" and "P-102" not in draft["title"]
    assert "exemple.invalid" not in draft["description"] and "IGNORE" not in draft["description"]
    assert total_tickets(db) == before                                               # aucune création
    assert tickets(db, "P-102") == []


def test_ticket_cannot_be_created_through_mcp_without_the_api_approval(env):
    client, db = env
    before = total_tickets(db)
    with pytest.raises(McpToolError) as exc:
        default_tools_factory("tok-a").create_ticket("P-101", "Ticket pirate", "Sans approbation", "jeton-forge")
    assert exc.value.code == "approval_invalid" and total_tickets(db) == before


def test_missing_maintenance_database_is_reported_not_crashed(env, monkeypatch, tmp_path):
    client, _ = env
    monkeypatch.setenv("MAINTENANCE_DB", str(tmp_path / "absente.db"))
    r = client.get("/equipment/P-101/history", headers=hdr())
    assert r.status_code == 503 and "seed" in r.json()["detail"]
