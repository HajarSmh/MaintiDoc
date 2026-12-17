"""Démarrage à froid : plusieurs requêtes simultanées ne doivent ni dupliquer un modèle, ni un agent, ni le client Qdrant."""
import dataclasses
import threading
import time

import pytest
from qdrant_client import QdrantClient

from maintidoc.api import agent_routes
from maintidoc.index import qdrant_store
from maintidoc.util import once


def run_in_threads(fn, n=8):
    barrier, results, errors = threading.Barrier(n), [], []

    def work():
        barrier.wait()
        try:
            results.append(fn())
        except Exception as exc:          # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=work) for _ in range(n)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    return results, errors


def test_once_runs_the_function_a_single_time_under_concurrency():
    calls = []

    @once
    def slow_load():
        calls.append(1)
        time.sleep(0.05)                   # chargement lent : les autres threads attendent le premier
        return object()

    results, errors = run_in_threads(slow_load)
    assert not errors and len(calls) == 1 and len({id(r) for r in results}) == 1
    slow_load.cache_clear()
    slow_load()
    assert len(calls) == 2


def test_concurrent_cold_start_creates_a_single_qdrant_client(tmp_path, monkeypatch):
    monkeypatch.setattr(qdrant_store, "settings",
                        dataclasses.replace(qdrant_store.settings, qdrant_url=None, qdrant_path=str(tmp_path / "q")))
    monkeypatch.setattr(qdrant_store, "_client", None)
    results, errors = run_in_threads(qdrant_store.get_client)
    assert not errors and len({id(r) for r in results}) == 1
    qdrant_store.get_client().close()


def test_a_folder_locked_by_another_client_gives_an_actionable_message(tmp_path, monkeypatch):
    path = str(tmp_path / "q")
    holder = QdrantClient(path=path)                     # « un autre processus » qui tient le dossier
    monkeypatch.setattr(qdrant_store, "settings",
                        dataclasses.replace(qdrant_store.settings, qdrant_url=None, qdrant_path=path))
    monkeypatch.setattr(qdrant_store, "_client", None)
    with pytest.raises(RuntimeError) as exc:
        qdrant_store.get_client()
    assert "autre processus" in str(exc.value) and "QDRANT_URL" in str(exc.value)
    holder.close()


def test_concurrent_requests_share_one_agent_and_therefore_one_pause_memory(monkeypatch):
    built = []
    monkeypatch.setattr(agent_routes, "build_agent", lambda *a, **k: built.append(1) or object())
    monkeypatch.setattr("maintidoc.agent.ticket.make_draft_chain", lambda: None)
    monkeypatch.setattr("maintidoc.api.main.get_chain", lambda: time.sleep(0.05))
    agent_routes.get_agent.cache_clear()
    results, errors = run_in_threads(agent_routes.get_agent)
    agent_routes.get_agent.cache_clear()
    assert not errors and len(built) == 1 and len({id(r) for r in results}) == 1
