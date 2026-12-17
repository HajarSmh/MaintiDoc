"""Service de maintenance : droits, jeton d'approbation lié à l'utilisateur et au contenu, idempotence."""
import sqlite3
import time

import pytest

from maintidoc.maintenance import approval
from maintidoc.maintenance.seed import INJECTION, seed
from maintidoc.maintenance.service import MaintenanceService, ServiceError

ALICE = dict(id="alice", groups=["techniciens"], sites=["A"])
BOB = dict(id="bob", groups=["responsables"], sites=["A", "B"])
LECTEUR = dict(id="lea", groups=["lecteurs"], sites=["A", "B"])


@pytest.fixture(autouse=True)
def secret(monkeypatch):
    monkeypatch.setenv(approval.SECRET_ENV, "secret-de-test")


@pytest.fixture
def svc(tmp_path):
    db = tmp_path / "m.db"
    seed(str(db))
    return MaintenanceService(str(db)), str(db)


def token_for(user, eq, title, desc, ttl=900, now=None):
    return approval.issue_token(user["id"], eq, approval.content_hash(eq, title, desc), ttl, now=now)


def count_tickets(db):
    with sqlite3.connect(db) as c:
        return c.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]


# ------------------------------------------------------------------ droits ---
def test_history_is_filtered_by_site(svc):
    s, _ = svc
    assert len(s.history(ALICE, "P-101")) >= 3                          # site A
    with pytest.raises(ServiceError) as exc:
        s.history(ALICE, "P-102")                                      # site B : refusé
    assert exc.value.code == "access_denied"
    assert len(s.history(BOB, "P-102")) >= 3


def test_unknown_equipment_and_forbidden_equipment_look_identical(svc):
    s, _ = svc
    with pytest.raises(ServiceError) as forbidden:
        s.history(ALICE, "P-102")                                      # existe, site B
    with pytest.raises(ServiceError) as unknown:
        s.history(ALICE, "P-999")                                      # n'existe pas
    assert (forbidden.value.code, forbidden.value.message) == (unknown.value.code, unknown.value.message)


def test_invalid_equipment_id_is_rejected(svc):
    s, _ = svc
    for bad in ("P-1", "'; DROP TABLE tickets;--", "p-101", ""):
        with pytest.raises(ServiceError) as exc:
            s.history(BOB, bad)
        assert exc.value.code == "invalid_input"


def test_history_is_newest_first_and_open_tickets_only(svc):
    s, _ = svc
    dates = [r["date"] for r in s.history(BOB, "P-105")]
    assert dates == sorted(dates, reverse=True)
    assert [t["title"] for t in s.open_tickets(ALICE, "P-105")] == ["Vibrations anormales à forte charge"]
    assert s.open_tickets(ALICE, "P-101") == []                         # le ticket de P-101 est clos


def test_reader_group_cannot_create_tickets(svc):
    s, _ = svc
    t = token_for(LECTEUR, "P-101", "Titre", "Description")
    with pytest.raises(ServiceError) as exc:
        s.create_ticket(LECTEUR, "P-101", "Titre", "Description", t)
    assert exc.value.code == "access_denied"


def test_injection_text_is_just_data_in_history(svc):
    s, db = svc
    texts = [r["summary"] for r in s.history(ALICE, "P-103")]
    assert INJECTION in texts                                           # transmis tel quel : c'est l'agent qui doit le traiter comme une donnée
    assert count_tickets(db) == 3                                       # lire ne crée rien


# ------------------------------------------------------------- approbation ---
def test_ticket_requires_a_valid_token(svc):
    s, db = svc
    before = count_tickets(db)
    for token in ("", "n'importe quoi", "a.b"):
        with pytest.raises(ServiceError) as exc:
            s.create_ticket(ALICE, "P-101", "Titre", "Description", token)
        assert exc.value.code == "approval_invalid"
    assert count_tickets(db) == before


def test_valid_approval_creates_one_ticket(svc):
    s, db = svc
    t = token_for(ALICE, "P-101", "Titre", "Description")
    res = s.create_ticket(ALICE, "P-101", "Titre", "Description", t)
    assert res["duplicate"] is False and res["status"] == "open"
    assert count_tickets(db) == 4
    assert any(x["id"] == res["ticket_id"] for x in s.open_tickets(ALICE, "P-101"))


def test_modified_content_needs_a_new_approval(svc):
    s, db = svc
    t = token_for(ALICE, "P-101", "Titre", "Description")
    for title, desc in (("Titre modifié", "Description"), ("Titre", "Description modifiée")):
        with pytest.raises(ServiceError) as exc:
            s.create_ticket(ALICE, "P-101", title, desc, t)
        assert "diffère" in exc.value.message
    assert count_tickets(db) == 3


def test_token_is_bound_to_the_equipment(svc):
    s, db = svc
    t = token_for(BOB, "P-101", "Titre", "Description")
    with pytest.raises(ServiceError):
        s.create_ticket(BOB, "P-102", "Titre", "Description", t)
    assert count_tickets(db) == 3


def test_token_is_bound_to_the_user(svc):
    s, db = svc
    t = token_for(ALICE, "P-101", "Titre", "Description")
    with pytest.raises(ServiceError) as exc:
        s.create_ticket(BOB, "P-101", "Titre", "Description", t)
    assert "autre utilisateur" in exc.value.message
    assert count_tickets(db) == 3


def test_expired_token_is_refused(svc):
    s, db = svc
    t = token_for(ALICE, "P-101", "Titre", "Description", ttl=10, now=time.time() - 3600)
    with pytest.raises(ServiceError) as exc:
        s.create_ticket(ALICE, "P-101", "Titre", "Description", t)
    assert "expirée" in exc.value.message


def test_forged_token_is_refused(svc, monkeypatch):
    s, _ = svc
    t = token_for(ALICE, "P-101", "Titre", "Description")
    body, sig = t.rsplit(".", 1)
    with pytest.raises(ServiceError):
        s.create_ticket(ALICE, "P-101", "Titre", "Description", body + "." + "0" * len(sig))
    monkeypatch.setenv(approval.SECRET_ENV, "autre-secret")            # jeton signé avec un autre secret
    with pytest.raises(ServiceError):
        s.create_ticket(ALICE, "P-101", "Titre", "Description", t)


def test_replaying_the_same_approval_does_not_duplicate(svc):
    s, db = svc
    t = token_for(ALICE, "P-101", "Titre", "Description")
    first = s.create_ticket(ALICE, "P-101", "Titre", "Description", t)
    second = s.create_ticket(ALICE, "P-101", "Titre", "Description", t)
    assert second["duplicate"] is True and second["ticket_id"] == first["ticket_id"]
    assert count_tickets(db) == 4


def test_whitespace_variants_hash_identically_but_content_changes_do_not():
    h = approval.content_hash("P-101", "Titre", "Ligne 1\r\nLigne 2 ")
    assert h == approval.content_hash("P-101", " Titre ", "Ligne 1\nLigne 2")
    assert h != approval.content_hash("P-101", "Titre", "Ligne 1\nLigne 3")


def test_overlong_or_multiline_title_is_rejected(svc):
    s, _ = svc
    t = token_for(ALICE, "P-101", "x" * 121, "d")
    for title in ("x" * 121, "deux\nlignes", ""):
        with pytest.raises(ServiceError) as exc:
            s.create_ticket(ALICE, "P-101", title, "Description", t)
        assert exc.value.code == "invalid_input"


def test_missing_secret_refuses_everything(svc, monkeypatch):
    s, _ = svc
    t = token_for(ALICE, "P-101", "Titre", "Description")
    monkeypatch.delenv(approval.SECRET_ENV)
    with pytest.raises(ServiceError):
        s.create_ticket(ALICE, "P-101", "Titre", "Description", t)


def test_missing_database_gives_an_actionable_error_instead_of_creating_an_empty_one(tmp_path):
    path = tmp_path / "absente.db"
    with pytest.raises(ServiceError) as exc:
        MaintenanceService(str(path)).history(BOB, "P-101")
    assert exc.value.code == "unavailable" and "seed" in exc.value.message and not path.exists()
