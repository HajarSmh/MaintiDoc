"""Approbation humaine d'un ticket : jeton signé, lié à l'utilisateur ET au contenu exact approuvé.

- L'API émet le jeton APRÈS le clic d'approbation de l'utilisateur ; le LLM n'a jamais accès au secret.
- Le serveur MCP le vérifie à chaque création : signature, expiration, utilisateur, équipement, empreinte du contenu.
- Le secret est injecté à l'exécution (variable MAINTIDOC_APPROVAL_SECRET), jamais écrit dans le dépôt.
"""
import base64
import hashlib
import hmac
import json
import logging
import os
import secrets
import time

log = logging.getLogger("maintidoc.approval")
SECRET_ENV = "MAINTIDOC_APPROVAL_SECRET"


class ApprovalError(Exception):
    pass


def normalize(text: str) -> str:
    """Forme canonique d'un texte de ticket : c'est elle qui est affichée, approuvée, signée puis enregistrée."""
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def content_hash(equipment_id: str, title: str, description: str) -> str:
    canonical = json.dumps([equipment_id, normalize(title), normalize(description)],
                           ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def ensure_secret() -> None:
    """Pour le processus API : sans secret fourni, en génère un pour la session (hérité par le serveur MCP)."""
    if not os.environ.get(SECRET_ENV):
        os.environ[SECRET_ENV] = secrets.token_hex(32)
        log.warning("%s absent : secret éphémère généré pour cette session.", SECRET_ENV)


def _secret() -> bytes:
    value = os.environ.get(SECRET_ENV)
    if not value:
        raise ApprovalError("Secret d'approbation non configuré.")
    return value.encode("utf-8")


def _sign(body: str) -> str:
    return hmac.new(_secret(), body.encode("ascii"), hashlib.sha256).hexdigest()


def issue_token(user_id: str, equipment_id: str, chash: str, ttl_s: int, now: float | None = None) -> str:
    payload = {"sub": user_id, "eq": equipment_id, "chash": chash,
               "nonce": secrets.token_hex(16), "exp": int((now or time.time()) + ttl_s)}
    body = base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode()).decode().rstrip("=")
    return f"{body}.{_sign(body)}"


def verify_token(token: str, user_id: str, equipment_id: str, chash: str, now: float | None = None) -> dict:
    """Retourne le contenu du jeton s'il est valide pour CET utilisateur et CE contenu, sinon ApprovalError."""
    generic = "Jeton d'approbation invalide."
    try:
        body, signature = token.rsplit(".", 1)
        if not hmac.compare_digest(signature, _sign(body)):
            raise ApprovalError(generic)
        payload = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
        expires, subject, eq, expected_hash = payload["exp"], payload["sub"], payload["eq"], payload["chash"]
        payload["nonce"]
    except ApprovalError:
        raise
    except (ValueError, KeyError, TypeError, UnicodeError):
        raise ApprovalError(generic)
    if expires < (now or time.time()):
        raise ApprovalError("Approbation expirée : relisez le ticket et approuvez à nouveau.")
    if subject != user_id:
        raise ApprovalError("Approbation émise pour un autre utilisateur.")
    if eq != equipment_id or not hmac.compare_digest(expected_hash, chash):
        raise ApprovalError("Le contenu du ticket diffère du contenu approuvé.")
    return payload
