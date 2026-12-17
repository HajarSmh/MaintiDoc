"""Serveur MCP de maintenance (transport stdio).

    python -m maintidoc.maintenance.server

Outils exposés : get_equipment_history, get_open_tickets, create_ticket.
L'identité vient du jeton MAINTIDOC_USER_TOKEN, RÉSOLU À CHAQUE APPEL ; les droits sont vérifiés à chaque appel.
Les erreurs métier sont renvoyées sous forme structurée {"ok": false, "error", "message"} (le SDK MCP 2.x masque le
détail des exceptions levées). Rien ne doit être écrit sur stdout : c'est le canal du protocole.
"""
import hmac
import os
from pathlib import Path

import yaml

try:                                              # SDK MCP 2.x
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:                               # SDK MCP 1.x
    from mcp.server.fastmcp import FastMCP as _Server

from ..config import settings
from .service import MaintenanceService, ServiceError

mcp = _Server("maintidoc-maintenance")


def resolve_user(token: str) -> dict | None:
    users = yaml.safe_load(Path(settings.users_file).read_text(encoding="utf-8"))["users"]
    for user in users:
        if token and hmac.compare_digest(str(user["token"]), token):
            return user
    return None


def _run(operation) -> dict:
    user = resolve_user(os.environ.get("MAINTIDOC_USER_TOKEN", ""))
    if user is None:
        return {"ok": False, "error": "unauthenticated", "message": "Identité inconnue."}
    try:
        return {"ok": True, **operation(MaintenanceService(settings.maintenance_db), user)}
    except ServiceError as exc:
        return {"ok": False, "error": exc.code, "message": exc.message}


@mcp.tool()
def get_equipment_history(equipment_id: str) -> dict:
    """Historique des dernières interventions d'un équipement (lecture seule)."""
    return _run(lambda svc, user: {"equipment_id": equipment_id, "items": svc.history(user, equipment_id)})


@mcp.tool()
def get_open_tickets(equipment_id: str) -> dict:
    """Tickets de maintenance ouverts pour un équipement (lecture seule)."""
    return _run(lambda svc, user: {"equipment_id": equipment_id, "items": svc.open_tickets(user, equipment_id)})


@mcp.tool()
def create_ticket(equipment_id: str, title: str, description: str, approval_token: str) -> dict:
    """Crée un ticket. Refusé sans jeton d'approbation valide, lié à l'utilisateur et au contenu exact."""
    return _run(lambda svc, user: svc.create_ticket(user, equipment_id, title, description, approval_token))


if __name__ == "__main__":
    mcp.run(transport="stdio")
