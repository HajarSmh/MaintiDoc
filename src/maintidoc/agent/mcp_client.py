"""Client MCP : appelle le serveur de maintenance par stdio, avec l'identité de l'utilisateur.

Une connexion par appel : le serveur ne garde aucun état et résout l'identité à chaque appel.
"""
import asyncio
import json
import os
import sys

from ..config import settings


class McpToolError(Exception):
    """Erreur métier renvoyée par le serveur (accès refusé, jeton invalide...) ou serveur indisponible."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


class McpClient:
    def __init__(self, user_token: str, timeout: float | None = None):
        self.user_token = user_token
        self.timeout = timeout or settings.mcp_timeout_s

    def call(self, tool: str, arguments: dict) -> dict:
        try:
            return asyncio.run(self._call_with_timeout(tool, arguments))
        except McpToolError:
            raise
        except Exception as exc:   # processus introuvable, délai dépassé, protocole... : jamais de trace brute
            raise McpToolError("unavailable", "Serveur de maintenance MCP indisponible.") from exc

    async def _call_with_timeout(self, tool: str, arguments: dict) -> dict:
        return await asyncio.wait_for(self._call(tool, arguments), timeout=self.timeout)

    async def _call(self, tool: str, arguments: dict) -> dict:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        params = StdioServerParameters(
            command=sys.executable, args=["-m", "maintidoc.maintenance.server"],
            env={**os.environ, "MAINTIDOC_USER_TOKEN": self.user_token})
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(tool, arguments)

        is_error = getattr(result, "is_error", None)
        if is_error is None:                      # SDK MCP 1.x
            is_error = getattr(result, "isError", False)
        text = "".join(c.text for c in result.content if getattr(c, "type", None) == "text")
        if is_error:
            raise McpToolError("tool_error", "Erreur interne du serveur de maintenance.")
        payload = json.loads(text)
        if not payload.get("ok", False):
            raise McpToolError(payload.get("error", "error"), payload.get("message", "Erreur."))
        return payload


class McpTools:
    """Les trois outils du cadrage, derrière une interface simple (remplaçable par un faux dans les tests)."""

    def __init__(self, client: McpClient):
        self.client = client

    def history(self, equipment_id: str) -> list[dict]:
        return self.client.call("get_equipment_history", {"equipment_id": equipment_id})["items"]

    def open_tickets(self, equipment_id: str) -> list[dict]:
        return self.client.call("get_open_tickets", {"equipment_id": equipment_id})["items"]

    def create_ticket(self, equipment_id: str, title: str, description: str, approval_token: str) -> dict:
        return self.client.call("create_ticket", {"equipment_id": equipment_id, "title": title,
                                                  "description": description, "approval_token": approval_token})


def default_tools_factory(user_token: str) -> McpTools:
    return McpTools(McpClient(user_token))
