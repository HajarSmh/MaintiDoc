"""Authentification de démonstration : jeton -> utilisateur fictif -> groupes.

Les groupes viennent TOUJOURS du serveur, jamais de la requête.
"""
import hmac
from functools import lru_cache
from pathlib import Path

import yaml
from fastapi import Header, HTTPException

from ..config import settings


@lru_cache(maxsize=1)
def get_users() -> list[dict]:
    return yaml.safe_load(Path(settings.users_file).read_text(encoding="utf-8"))["users"]


def current_user(authorization: str | None = Header(default=None)) -> dict:
    scheme, _, token = (authorization or "").partition(" ")
    if scheme.lower() == "bearer" and token:
        for user in get_users():
            if hmac.compare_digest(user["token"], token):
                return user
    raise HTTPException(status_code=401, detail="Authentification requise ou invalide.")
