"""Bot Telegram : identité, conversations privées, approbation du contenu affiché, secret du bot."""
import json

import httpx
import pytest

from maintidoc.clients import telegram_bot as tb

USERS = [dict(id="alice", token="tok-a"), dict(id="bob", token="tok-b")]
HASH = "ab" * 32
DRAFT = dict(equipment_id="P-101", title="[P-101] Voyant", description="Texte exact.", sources=[], content_hash=HASH)
ANSWER = dict(run_id="f" * 32, status="awaiting_approval", answer="Le seuil est de 90 °C.", equipment_id="P-101",
              citations=[dict(document_id="manuel_pompe_p101", page=2, element_id="table_2_1")], proposed_action=DRAFT)


class FakeTg:
    def __init__(self):
        self.sent, self.calls = [], []

    def call(self, method, **kw):
        self.calls.append((method, kw))

    def send(self, chat, text, buttons=None):
        self.sent.append((chat, text, buttons))

    def download(self, file_id):
        return b"JPEG" + file_id.encode()


class FakeApi:
    def __init__(self, **routes):
        self.routes, self.calls = routes, []

    def call(self, token, method, path, **kw):
        self.calls.append((token, method, path, kw))
        out = self.routes[path.strip("/").replace("/", "_").replace("-", "")]
        if isinstance(out, Exception):
            raise out
        return out


def bot(**routes):
    return tb.Bot(FakeApi(**routes), FakeTg(), {1: USERS[0], 2: USERS[1]})


def msg(text=None, sender=1, chat="private", **kw):
    return dict(update_id=1, message={"chat": {"id": sender, "type": chat}, "from": {"id": sender}, "text": text, **kw})


def click(data, sender=1):
    return dict(update_id=2, callback_query={"id": "c", "from": {"id": sender}, "data": data})


def test_unknown_account_gets_nothing_from_the_api():
    b = bot()
    b.handle(msg("Seuil de P-101 ?", sender=99))
    b.handle(click(f"ok:{'f' * 32}:{HASH[:16]}", sender=99))
    assert b.api.calls == [] and "99" in b.tg.sent[0][1]


def test_group_conversations_are_ignored():
    b = bot()
    b.handle(msg("Seuil de P-101 ?", chat="group"))
    assert b.api.calls == [] and b.tg.sent == []


def test_question_uses_the_identity_of_the_sender_and_shows_sources_and_draft():
    b = bot(agent_ask=ANSWER)
    b.handle(msg("Que signifie le voyant orange sur P-101 ?", sender=2))
    assert b.api.calls[0][0] == "tok-b"
    texts = [t for _, t, _ in b.tg.sent]
    assert "manuel_pompe_p101, page 2" in texts[1] and DRAFT["title"] in texts[2] and DRAFT["description"] in texts[2]
    buttons = b.tg.sent[2][2]
    assert all(len(x["callback_data"].encode()) <= 64 for x in buttons)


def test_approval_sends_the_full_hash_once_and_only_for_the_owner():
    b = bot(agent_ask=ANSWER, agent_approve=dict(status="ticket_created", ticket=dict(ticket_id=7), equipment_id="P-101"))
    b.handle(msg("Prépare un ticket pour P-101"))
    ok = b.tg.sent[-1][2][0]["callback_data"]
    b.handle(click(ok, sender=2))                                      # un autre utilisateur associé
    b.handle(click(ok[:-3] + "zzz"))                                   # bouton falsifié
    assert len(b.api.calls) == 1
    b.handle(click(ok))
    assert b.api.calls[-1][2:] == ("/agent/approve", {"json": {"run_id": "f" * 32, "content_hash": HASH}})
    assert "n° 7" in b.tg.sent[-1][1]
    b.handle(click(ok))
    assert len(b.api.calls) == 2 and "plus disponible" in b.tg.sent[-1][1]


def test_cancel():
    b = bot(agent_ask=ANSWER, agent_cancel=dict(status="cancelled"))
    b.handle(msg("Prépare un ticket pour P-101"))
    b.handle(click(b.tg.sent[-1][2][1]["callback_data"]))
    assert b.api.calls[-1][2] == "/agent/cancel" and "rien n'a été enregistré" in b.tg.sent[-1][1]


def test_photo_takes_the_largest_size_and_the_caption():
    b = bot(agent_ask_photo=ANSWER | dict(status="answered", proposed_action=None))
    b.handle(msg(caption="Et ce voyant ?", photo=[dict(file_id="petit", width=90), dict(file_id="grand", width=1280)]))
    kw = b.api.calls[0][3]
    assert kw["data"]["question"] == "Et ce voyant ?" and kw["files"]["file"][1] == b"JPEGgrand"


def test_commands():
    b = bot(equipment_P101_history=dict(items=[dict(date="2026-09-01", technician="M. D", summary="Filtre")]),
            equipment_P101_tickets=dict(items=[]))
    b.handle(msg("/history p-101"))
    b.handle(msg("/tickets@maintidoc_bot P-101"))
    b.handle(msg("/history"))
    b.handle(msg("/start"))
    texts = [t for _, t, _ in b.tg.sent]
    assert "2026-09-01" in texts[0] and "aucun élément" in texts[1] and "Exemple" in texts[2] and texts[3] == tb.HELP


def test_api_refusal_is_relayed_and_a_crash_does_not_stop_the_bot():
    b = bot(agent_ask=tb.ApiError("Quota atteint"))
    b.handle(msg("Seuil de P-101 ?"))
    assert b.tg.sent[-1][1] == "Quota atteint"
    b = bot(agent_ask=KeyError("détail interne"))
    b.handle(msg("Seuil de P-101 ?"))
    assert "détail interne" not in b.tg.sent[-1][1]


def test_links_are_strict():
    assert tb.parse_links("1:alice, 2:bob", USERS)[2]["token"] == "tok-b" and tb.parse_links("", USERS) == {}
    for bad in ("1:carol", "abc:alice", "alice"):
        with pytest.raises(ValueError):
            tb.parse_links(bad, USERS)


def test_bot_token_never_appears_in_errors():
    def down(request):
        raise httpx.ConnectError(f"échec {request.url}")
    tg = tb.Telegram("SECRET123", httpx.Client(transport=httpx.MockTransport(down)))
    for action in (lambda: tg.send(1, "x"), lambda: tg.download("f")):
        with pytest.raises(RuntimeError) as exc:
            action()
        assert "SECRET123" not in str(exc.value) and exc.value.__suppress_context__


def test_long_messages_are_split_with_buttons_on_the_last_part():
    bodies = []

    def ok(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"ok": True, "result": {}})
    tb.Telegram("t", httpx.Client(transport=httpx.MockTransport(ok))).send(1, "a" * 9000, [{"text": "x"}])
    assert [len(b["text"]) for b in bodies] == [4000, 4000, 1000]
    assert ["reply_markup" in b for b in bodies] == [False, False, True] and "parse_mode" not in bodies[0]
