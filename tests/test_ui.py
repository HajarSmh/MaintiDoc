"""Interface Streamlit : mode assistant, carte d'approbation (test d'interface avec API simulée)."""
from pathlib import Path
from unittest.mock import patch

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "ui" / "app.py")
MODE_AGENT = "Assistant : historique et ticket"
HASH = "a" * 64
DRAFT = {"equipment_id": "P-101", "title": "[P-101] Voyant orange", "description": "Alarme signalée.", "sources": [],
         "content_hash": HASH}
AWAITING = {"run_id": "run1", "status": "awaiting_approval", "answer": "Le seuil est de 90 °C.", "citations": [],
            "uncertainties": [], "equipment_id": "P-101", "proposed_action": DRAFT, "notes": [],
            "history": [{"date": "2026-09-14", "technician": "M. Durand", "summary": "Alarme du voyant orange."}],
            "open_tickets": None, "ticket": None, "budgets": {"mcp_calls": 2}}
CREATED = AWAITING | {"status": "ticket_created", "proposed_action": None, "ticket": {"ticket_id": 42}}


@pytest.fixture(autouse=True)
def users_file(monkeypatch):
    monkeypatch.setenv("USERS_FILE", str(ROOT / "data" / "users.yaml"))


class Resp:
    def __init__(self, payload, status=200):
        self._payload, self.status_code, self.text = payload, status, str(payload)

    def json(self):
        return self._payload


def make_api(routes):
    calls = []

    def fake_request(method, url, **kwargs):
        calls.append((method, url.split("8000")[-1], kwargs.get("json")))
        return routes[url.split("8000")[-1]]
    return fake_request, calls


def button(at, label):
    return next(b for b in at.button if b.label == label)


def open_agent_draft(routes):
    fake, calls = make_api(routes)
    patcher = patch("requests.request", fake)
    patcher.start()
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.radio[0].set_value(MODE_AGENT)
    at.text_area[0].set_value("Consulte l'historique de P-101 et prépare un ticket si nécessaire")
    button(at, "Poser la question").click().run()
    return at, calls, patcher


def test_simple_mode_shows_a_sourced_answer():
    answer = {"status": "answered", "answer": "Le seuil est de 90 °C.", "citations": [], "uncertainties": [],
              "meta": {"top_score": 0.7}}
    fake, calls = make_api({"/ask": Resp(answer)})
    with patch("requests.request", fake):
        at = AppTest.from_file(APP, default_timeout=30).run()
        at.text_area[0].set_value("Quel est le seuil du voyant orange sur la pompe P-101 ?")
        button(at, "Poser la question").click().run()
    assert not at.exception and at.success[0].value == "Réponse sourcée"
    assert calls[0][1] == "/ask"


def test_agent_mode_shows_history_and_an_editable_draft_with_approval_buttons():
    at, calls, patcher = open_agent_draft({"/agent/ask": Resp(AWAITING)})
    try:
        assert not at.exception and calls[0][1] == "/agent/ask"
        assert at.text_input[0].value == DRAFT["title"]
        assert at.table                                                     # historique des interventions
        assert not button(at, "Approuver ce contenu").disabled
        assert button(at, "Enregistrer la modification").disabled           # rien à enregistrer
    finally:
        patcher.stop()


def test_approving_sends_the_hash_of_the_content_that_was_displayed():
    at, calls, patcher = open_agent_draft({"/agent/ask": Resp(AWAITING), "/agent/approve": Resp(CREATED)})
    try:
        button(at, "Approuver ce contenu").click().run()
        assert ("POST", "/agent/approve", {"run_id": "run1", "content_hash": HASH}) in calls
        assert any("42" in s.value for s in at.success)
    finally:
        patcher.stop()


def test_editing_the_text_blocks_approval_until_the_change_is_saved():
    edited = AWAITING | {"proposed_action": DRAFT | {"title": "[P-101] Nouveau titre", "content_hash": "b" * 64}}
    at, calls, patcher = open_agent_draft({"/agent/ask": Resp(AWAITING), "/agent/edit": Resp(edited)})
    try:
        at.text_input[0].set_value("[P-101] Nouveau titre").run()
        assert button(at, "Approuver ce contenu").disabled and not button(at, "Enregistrer la modification").disabled
        assert at.warning
        button(at, "Enregistrer la modification").click().run()
        assert ("POST", "/agent/edit", {"run_id": "run1", "title": "[P-101] Nouveau titre",
                                        "description": DRAFT["description"]}) in calls
        assert not button(at, "Approuver ce contenu").disabled              # nouvelle empreinte, nouvelle approbation
    finally:
        patcher.stop()


def test_cancel_button_calls_the_cancel_route():
    cancelled = AWAITING | {"status": "cancelled", "proposed_action": None}
    at, calls, patcher = open_agent_draft({"/agent/ask": Resp(AWAITING), "/agent/cancel": Resp(cancelled)})
    try:
        button(at, "Annuler").click().run()
        assert ("POST", "/agent/cancel", {"run_id": "run1"}) in calls
        assert not [b for b in at.button if b.label == "Approuver ce contenu"]
    finally:
        patcher.stop()


def test_switching_user_discards_the_draft_of_the_previous_user():
    at, _, patcher = open_agent_draft({"/agent/ask": Resp(AWAITING)})
    try:
        at.sidebar.selectbox[0].select_index(1).run()
        assert not [b for b in at.button if b.label == "Approuver ce contenu"]
    finally:
        patcher.stop()


def test_visual_observation_is_shown_apart_from_the_sources():
    seen = AWAITING | {"status": "answered", "proposed_action": None,
                       "visual": {"legible": True, "equipment_id": "P-101", "lit": ["orange"], "issues": ["reflet"]}}
    at, _, patcher = open_agent_draft({"/agent/ask": Resp(seen)})
    try:
        assert not at.exception and any("à confirmer" in s.value for s in at.subheader)
        assert any("Plaque lue : P-101" in m.value and "orange" in m.value for m in at.markdown)
    finally:
        patcher.stop()
