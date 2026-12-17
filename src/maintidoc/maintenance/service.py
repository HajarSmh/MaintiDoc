"""Service de maintenance de démonstration (SQLite) : données fictives, droits vérifiés à chaque appel.

Deux niveaux de droits distincts :
- documents : groupes de l'utilisateur (déjà appliqués par le RAG) ;
- données d'exploitation : permission du groupe ET site de l'équipement (ce module).
"""
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from . import approval

PERMISSIONS = {
    "techniciens": {"history:read", "ticket:read", "ticket:create"},
    "responsables": {"history:read", "ticket:read", "ticket:create"},
    "lecteurs": {"history:read", "ticket:read"},
}
DENIED = "Équipement introuvable ou accès refusé."   # même message : on ne révèle pas l'existence d'un équipement
EQUIPMENT_RE = re.compile(r"^[A-Z]-\d{3}$")
CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

SCHEMA = """
CREATE TABLE IF NOT EXISTS equipment(id TEXT PRIMARY KEY, family TEXT NOT NULL, site TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS interventions(
    id INTEGER PRIMARY KEY AUTOINCREMENT, equipment_id TEXT NOT NULL, date TEXT NOT NULL,
    technician TEXT NOT NULL, summary TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS tickets(
    id INTEGER PRIMARY KEY AUTOINCREMENT, equipment_id TEXT NOT NULL, title TEXT NOT NULL,
    description TEXT NOT NULL, status TEXT NOT NULL, created_by TEXT NOT NULL, created_at TEXT NOT NULL,
    approval_nonce TEXT UNIQUE);
"""


class ServiceError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


def _valid_text(value: str, label: str, max_len: int, single_line: bool = False) -> str:
    value = approval.normalize(value) if isinstance(value, str) else ""
    if not value or len(value) > max_len:
        raise ServiceError("invalid_input", f"{label} : 1 à {max_len} caractères attendus.")
    if CONTROL_CHARS.search(value) or (single_line and "\n" in value):
        raise ServiceError("invalid_input", f"{label} : caractères non autorisés.")
    return value


class MaintenanceService:
    def __init__(self, db_path: str):
        self.db_path = db_path

    def _conn(self) -> sqlite3.Connection:
        if not Path(self.db_path).is_file():     # sqlite3 créerait silencieusement une base vide
            raise ServiceError("unavailable", "Base de maintenance introuvable : "
                                              "lancez « python -m maintidoc.maintenance.seed ».")
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    @staticmethod
    def _authorize(conn, user: dict, permission: str, equipment_id: str) -> None:
        if not isinstance(equipment_id, str) or not EQUIPMENT_RE.match(equipment_id):
            raise ServiceError("invalid_input", "Identifiant d'équipement invalide (exemple : P-101).")
        granted = set().union(*(PERMISSIONS.get(g, set()) for g in user.get("groups", [])))
        row = conn.execute("SELECT site FROM equipment WHERE id = ?", (equipment_id,)).fetchone()
        if permission not in granted or row is None or row["site"] not in user.get("sites", []):
            raise ServiceError("access_denied", DENIED)

    def history(self, user: dict, equipment_id: str, limit: int = 10) -> list[dict]:
        with closing(self._conn()) as conn:
            self._authorize(conn, user, "history:read", equipment_id)
            rows = conn.execute(
                "SELECT date, technician, summary FROM interventions WHERE equipment_id = ? "
                "ORDER BY date DESC, id DESC LIMIT ?", (equipment_id, limit)).fetchall()
        return [dict(r) for r in rows]

    def open_tickets(self, user: dict, equipment_id: str) -> list[dict]:
        with closing(self._conn()) as conn:
            self._authorize(conn, user, "ticket:read", equipment_id)
            rows = conn.execute(
                "SELECT id, title, status, created_at FROM tickets WHERE equipment_id = ? AND status = 'open' "
                "ORDER BY id DESC", (equipment_id,)).fetchall()
        return [dict(r) for r in rows]

    def create_ticket(self, user: dict, equipment_id: str, title: str, description: str,
                      approval_token: str) -> dict:
        title = _valid_text(title, "Titre", 120, single_line=True)
        description = _valid_text(description, "Description", 2000)
        with closing(self._conn()) as conn:
            self._authorize(conn, user, "ticket:create", equipment_id)
            chash = approval.content_hash(equipment_id, title, description)
            try:
                payload = approval.verify_token(approval_token or "", user["id"], equipment_id, chash)
            except approval.ApprovalError as exc:
                raise ServiceError("approval_invalid", str(exc))
            nonce = payload["nonce"]
            existing = conn.execute("SELECT id FROM tickets WHERE approval_nonce = ?", (nonce,)).fetchone()
            if existing is None:
                try:
                    cur = conn.execute(
                        "INSERT INTO tickets(equipment_id, title, description, status, created_by, created_at, "
                        "approval_nonce) VALUES (?, ?, ?, 'open', ?, ?, ?)",
                        (equipment_id, title, description, user["id"],
                         datetime.now(timezone.utc).isoformat(timespec="seconds"), nonce))
                    conn.commit()
                    return {"ticket_id": cur.lastrowid, "status": "open", "duplicate": False}
                except sqlite3.IntegrityError:      # deux créations simultanées avec le même jeton
                    existing = conn.execute("SELECT id FROM tickets WHERE approval_nonce = ?", (nonce,)).fetchone()
            return {"ticket_id": existing["id"], "status": "open", "duplicate": True}
