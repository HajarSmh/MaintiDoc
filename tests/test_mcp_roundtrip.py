"""Aller-retour RÉEL avec le serveur MCP (processus séparé, transport stdio)."""
import pytest

pytest.importorskip("mcp")

from maintidoc.agent.mcp_client import McpClient, McpTools, McpToolError   # noqa: E402
from maintidoc.maintenance import approval                                  # noqa: E402
from maintidoc.maintenance.seed import seed                                 # noqa: E402


@pytest.fixture
def env(tmp_path, monkeypatch):
    db = tmp_path / "m.db"
    seed(str(db))
    users = tmp_path / "users.yaml"
    users.write_text("users:\n"
                     "  - {id: alice, token: tok-a, groups: [techniciens], sites: [A]}\n"
                     "  - {id: bob, token: tok-b, groups: [responsables], sites: [A, B]}\n", encoding="utf-8")
    monkeypatch.setenv("MAINTENANCE_DB", str(db))
    monkeypatch.setenv("USERS_FILE", str(users))
    monkeypatch.setenv(approval.SECRET_ENV, "secret-de-test")
    return db


def test_history_through_the_real_mcp_server(env):
    items = McpTools(McpClient("tok-a")).history("P-101")
    assert len(items) >= 3 and set(items[0]) == {"date", "technician", "summary"}


def test_identity_is_resolved_on_each_call(env):
    with pytest.raises(McpToolError) as exc:
        McpTools(McpClient("tok-a")).history("P-102")                  # site B : refusé pour alice
    assert exc.value.code == "access_denied"
    assert McpTools(McpClient("tok-b")).history("P-102")               # bob y a accès
    with pytest.raises(McpToolError) as exc:
        McpTools(McpClient("jeton-inconnu")).history("P-101")
    assert exc.value.code == "unauthenticated"


def test_create_ticket_needs_the_approval_token_end_to_end(env):
    tools = McpTools(McpClient("tok-a"))
    with pytest.raises(McpToolError) as exc:
        tools.create_ticket("P-101", "Titre", "Description", "faux-jeton")
    assert exc.value.code == "approval_invalid"
    token = approval.issue_token("alice", "P-101", approval.content_hash("P-101", "Titre", "Description"), 900)
    created = tools.create_ticket("P-101", "Titre", "Description", token)
    assert created["duplicate"] is False
    assert tools.create_ticket("P-101", "Titre", "Description", token)["duplicate"] is True   # rejeu : pas de doublon
    assert any(t["id"] == created["ticket_id"] for t in tools.open_tickets("P-101"))


def test_unreachable_server_becomes_a_clean_error(env, monkeypatch):
    monkeypatch.setattr("maintidoc.agent.mcp_client.sys.executable", "/chemin/inexistant/python")
    with pytest.raises(McpToolError) as exc:
        McpTools(McpClient("tok-a", timeout=5)).history("P-101")
    assert exc.value.code == "unavailable"
