"""Quota par utilisateur : fenêtre glissante d'une heure sur les routes qui sollicitent un modèle.

Compteurs en mémoire : suffisant pour un seul processus API (à placer dans une base partagée au-delà).
"""
import threading
import time
from collections import deque

from fastapi import Depends, HTTPException

from ..config import settings
from . import auth

WINDOW_S = 3600
_hits: dict[str, deque] = {}
_lock = threading.Lock()


def reset() -> None:
    with _lock:
        _hits.clear()


def consume(user_id: str, now: float | None = None) -> None:
    now = time.monotonic() if now is None else now
    with _lock:
        hits = _hits.setdefault(user_id, deque())
        while hits and now - hits[0] >= WINDOW_S:
            hits.popleft()
        if len(hits) >= settings.quota_per_hour:
            wait = max(1, int(WINDOW_S - (now - hits[0]))) if hits else WINDOW_S
            raise HTTPException(status_code=429, headers={"Retry-After": str(wait)},
                                detail=f"Quota atteint ({settings.quota_per_hour} demandes par heure). "
                                       f"Réessayez dans {wait // 60 + 1} minute(s).")
        hits.append(now)


def limited_user(user: dict = Depends(auth.current_user)) -> dict:
    """Utilisateur authentifié dont la demande est décomptée du quota."""
    consume(user["id"])
    return user
