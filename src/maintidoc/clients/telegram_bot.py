"""Client Telegram de MaintiDoc : questions, photos, /history, /tickets et approbation d'un ticket par bouton.

    python -m maintidoc.clients.telegram_bot

- Aucun droit propre : le bot appelle l'API avec l'identité du technicien, qui applique ses contrôles habituels.
- Un compte Telegram inconnu n'obtient rien. L'association est fixée par l'administrateur, hors de la conversation :
  TELEGRAM_LINKS="123456789:alice,987654321:bob" (identifiant numérique Telegram : utilisateur MaintiDoc).
- Conversations privées uniquement : une réponse peut contenir un extrait à accès restreint.
- Le bouton « Approuver » porte sur l'empreinte du contenu AFFICHÉ dans ce message.
- Interrogation longue (getUpdates) : aucune adresse publique ni port entrant à ouvrir.
"""
import logging
import os
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import httpx

from ..agent.intent import extract_equipment_ids

log = logging.getLogger("maintidoc.telegram")
MAX_MESSAGE = 4000                 # limite de Telegram : 4096 caractères
MAX_PENDING = 500
HELP = ("MaintiDoc, assistant documentaire de maintenance.\n\n"
        "- Écrivez votre question en citant le modèle (P-101, C-201).\n"
        "- Ou envoyez une photo du panneau, avec la question en légende.\n"
        "- /history P-101 : dernières interventions\n- /tickets P-101 : tickets ouverts\n\n"
        "Aide documentaire uniquement : ne remplace ni les procédures de sécurité ni un technicien habilité.")
LABEL = {"answered": "Réponse sourcée", "needs_clarification": "Précision nécessaire", "abstained": "Abstention",
         "awaiting_approval": "Réponse et brouillon de ticket", "ticket_created": "Ticket créé", "cancelled": "Annulé",
         "error": "Erreur", "budget_exceeded": "Budget de traitement dépassé", "denied": "Accès refusé"}


class ApiError(Exception):
    pass


def parse_links(raw: str, users: list[dict]) -> dict[int, dict]:
    """« id:utilisateur,... » -> {identifiant Telegram : utilisateur}. Toute erreur bloque le démarrage."""
    by_id, links = {u["id"]: u for u in users}, {}
    for item in filter(None, (x.strip() for x in raw.split(","))):
        chat, _, name = item.partition(":")
        if not chat.strip().isdigit() or name.strip() not in by_id:
            raise ValueError("TELEGRAM_LINKS invalide : format attendu « 123456789:alice,987654321:bob », "
                             "avec des utilisateurs existants.")
        links[int(chat)] = by_id[name.strip()]
    return links


class MaintiDocApi:
    def __init__(self, base_url: str, client: httpx.Client | None = None):
        self.base_url, self.client = base_url.rstrip("/"), client or httpx.Client(timeout=900)

    def call(self, token: str, method: str, path: str, **kwargs) -> dict:
        try:
            r = self.client.request(method, self.base_url + path, headers={"Authorization": f"Bearer {token}"}, **kwargs)
        except httpx.HTTPError as exc:
            raise ApiError("Le service MaintiDoc est injoignable.") from exc
        if r.status_code != 200:
            try:
                detail = r.json().get("detail")
            except ValueError:
                detail = None
            raise ApiError(detail if isinstance(detail, str) else f"Demande refusée (code {r.status_code}).")
        return r.json()


class Telegram:
    def __init__(self, token: str, client: httpx.Client | None = None):
        self._base, self.client = f"https://api.telegram.org/bot{token}", client or httpx.Client(timeout=70)
        self._files = f"https://api.telegram.org/file/bot{token}"

    def call(self, method: str, **params):
        try:
            r = self.client.post(f"{self._base}/{method}", json=params)
            data = r.json()
        except (httpx.HTTPError, ValueError) as exc:
            # L'URL contient le jeton du bot : l'exception d'origine ne doit jamais atteindre les journaux.
            raise RuntimeError(f"Telegram injoignable ({type(exc).__name__})") from None
        if not data.get("ok"):
            raise RuntimeError(f"Telegram a refusé {method} (code {data.get('error_code')})")
        return data["result"]

    def updates(self, offset: int | None) -> list[dict]:
        return self.call("getUpdates", offset=offset, timeout=50, allowed_updates=["message", "callback_query"])

    def send(self, chat_id: int, text: str, buttons: list | None = None) -> None:
        """Texte brut (pas de Markdown) : un contenu de document ne peut pas produire de mise en forme ni de lien masqué."""
        parts = [text[i:i + MAX_MESSAGE] for i in range(0, len(text), MAX_MESSAGE)] or [""]
        for i, part in enumerate(parts):
            extra = {"reply_markup": {"inline_keyboard": [buttons]}} if buttons and i == len(parts) - 1 else {}
            self.call("sendMessage", chat_id=chat_id, text=part, link_preview_options={"is_disabled": True}, **extra)

    def download(self, file_id: str) -> bytes:
        path = self.call("getFile", file_id=file_id)["file_path"]
        try:
            r = self.client.get(f"{self._files}/{path}")
            r.raise_for_status()
        except httpx.HTTPError as exc:
            raise RuntimeError(f"Téléchargement de la photo impossible ({type(exc).__name__})") from None
        return r.content


# ------------------------------------------------------------------ mise en forme ---
def format_answer(data: dict) -> str:
    lines = [f"[{LABEL.get(data['status'], data['status'])}]", data.get("answer") or ""]
    if data.get("clarification_question"):
        lines.append(data["clarification_question"])
    if data.get("citations"):
        lines.append("\nSources :")
        lines += [f"- {c['document_id']}, page {c['page']} ({c['element_id']})" for c in data["citations"]]
    lines += [f"Incertitude : {u}" for u in data.get("uncertainties", [])]
    lines += [f"Note : {n}" for n in data.get("notes", [])]
    if data.get("history"):
        lines.append(f"\n{format_items('history', data.get('equipment_id'), data['history'])}")
    return "\n".join(x for x in lines if x)


def format_items(kind: str, equipment_id: str, items: list[dict]) -> str:
    title = "Dernières interventions" if kind == "history" else "Tickets ouverts"
    if not items:
        return f"{title} ({equipment_id}) : aucun élément."
    rows = ([f"- {i['date']}, {i['technician']} : {i['summary']}" for i in items] if kind == "history"
            else [f"- n° {i['id']} : {i['title']}" for i in items])
    return f"{title} ({equipment_id}) :\n" + "\n".join(rows)


def format_draft(draft: dict) -> str:
    return (f"BROUILLON DE TICKET À RELIRE\nÉquipement : {draft['equipment_id']}\nTitre : {draft['title']}\n\n"
            f"{draft['description']}\n\nEmpreinte : {draft['content_hash'][:12]}\n"
            "Rien n'est créé sans votre accord. Pour modifier le texte, utilisez l'interface web.")


class Bot:
    def __init__(self, api: MaintiDocApi, telegram: Telegram, links: dict[int, dict]):
        self.api, self.tg, self.links = api, telegram, links
        self._pending: OrderedDict[str, tuple[int, str]] = OrderedDict()     # run_id -> (compte, empreinte affichée)
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- entrée ---
    def handle(self, update: dict) -> None:
        """Ne lève jamais : une demande en erreur ne doit pas arrêter le bot."""
        chat_id = None
        try:
            if "callback_query" in update:
                query = update["callback_query"]
                chat_id = query["from"]["id"]
                self.tg.call("answerCallbackQuery", callback_query_id=query["id"])
                self._decide(chat_id, query.get("data") or "")
            elif "message" in update:
                message = update["message"]
                if message.get("chat", {}).get("type") != "private" or "from" not in message:
                    return
                chat_id = message["from"]["id"]
                self._message(chat_id, message)
        except ApiError as exc:
            self._safe_send(chat_id, str(exc))
        except Exception as exc:                 # noqa: BLE001
            log.warning("demande telegram en erreur : %s", type(exc).__name__)
            self._safe_send(chat_id, "La demande n'a pas pu être traitée. Réessayez dans un instant.")

    def _safe_send(self, chat_id, text) -> None:
        try:
            if chat_id is not None:
                self.tg.send(chat_id, text)
        except Exception as exc:                 # noqa: BLE001
            log.warning("envoi telegram impossible : %s", type(exc).__name__)

    def _user(self, chat_id: int) -> dict | None:
        user = self.links.get(chat_id)
        if user is None:
            self.tg.send(chat_id, "Ce compte Telegram n'est pas associé à un utilisateur MaintiDoc. "
                                  f"Transmettez cet identifiant à votre responsable : {chat_id}")
        return user

    def _message(self, chat_id: int, message: dict) -> None:
        user = self._user(chat_id)
        if user is None:
            return
        text = (message.get("text") or message.get("caption") or "").strip()
        command = text.split()[0].split("@")[0].lower() if text.startswith("/") else None
        if command in ("/history", "/tickets"):
            return self._items(chat_id, user, "history" if command == "/history" else "tickets", text)
        if command:
            return self.tg.send(chat_id, HELP)
        if message.get("photo"):
            return self._photo(chat_id, user, message["photo"], text or "Que signifie ce voyant ?")
        if len(text) < 3:
            return self.tg.send(chat_id, HELP)
        self._working(chat_id)
        self._reply(chat_id, self.api.call(user["token"], "POST", "/agent/ask", json={"question": text[:1000]}))

    # --------------------------------------------------------------- actions ---
    def _working(self, chat_id: int) -> None:
        self.tg.send(chat_id, "Recherche en cours...")

    def _items(self, chat_id: int, user: dict, kind: str, text: str) -> None:
        ids = extract_equipment_ids(text)
        if len(ids) != 1:
            return self.tg.send(chat_id, f"Indiquez un équipement. Exemple : /{kind} P-101")
        data = self.api.call(user["token"], "GET", f"/equipment/{ids[0]}/{kind}")
        self.tg.send(chat_id, format_items(kind, ids[0], data["items"]))

    def _photo(self, chat_id: int, user: dict, sizes: list[dict], question: str) -> None:
        self._working(chat_id)
        image = self.tg.download(max(sizes, key=lambda s: s.get("width", 0))["file_id"])
        self._reply(chat_id, self.api.call(user["token"], "POST", "/agent/ask/photo", data={"question": question[:1000]},
                                           files={"file": ("photo.jpg", image, "image/jpeg")}))

    def _reply(self, chat_id: int, data: dict) -> None:
        self.tg.send(chat_id, format_answer(data))
        draft = data.get("proposed_action")
        if data["status"] == "awaiting_approval" and draft:
            run_id, chash = data["run_id"], draft["content_hash"]
            with self._lock:
                self._pending[run_id] = (chat_id, chash)
                while len(self._pending) > MAX_PENDING:
                    self._pending.popitem(last=False)
            # 64 octets au maximum par bouton : l'empreinte complète reste côté bot.
            self.tg.send(chat_id, format_draft(draft), buttons=[
                {"text": "Approuver ce contenu", "callback_data": f"ok:{run_id}:{chash[:16]}"},
                {"text": "Annuler", "callback_data": f"no:{run_id}:{chash[:16]}"}])

    def _decide(self, chat_id: int, data: str) -> None:
        user = self._user(chat_id)
        if user is None:
            return
        action, _, rest = data.partition(":")
        run_id, _, prefix = rest.partition(":")
        with self._lock:
            owner, chash = self._pending.get(run_id, (None, ""))
            if owner != chat_id or action not in ("ok", "no") or not prefix or not chash.startswith(prefix):
                known = False
            else:
                known = True
                del self._pending[run_id]
        if not known:
            return self.tg.send(chat_id, "Ce brouillon n'est plus disponible : relancez votre demande.")
        if action == "no":
            result = self.api.call(user["token"], "POST", "/agent/cancel", json={"run_id": run_id})
        else:
            result = self.api.call(user["token"], "POST", "/agent/approve", json={"run_id": run_id, "content_hash": chash})
        ticket = result.get("ticket")
        if ticket:
            self.tg.send(chat_id, f"Ticket n° {ticket['ticket_id']} enregistré pour {result.get('equipment_id')}.")
        else:
            self.tg.send(chat_id, "Annulé : rien n'a été enregistré." if result["status"] == "cancelled"
                         else "Le ticket n'a pas été créé. Relancez votre demande.")

    # ---------------------------------------------------------------- boucle ---
    def run(self) -> None:
        offset = None
        with ThreadPoolExecutor(max_workers=4) as pool:
            while True:
                try:
                    for update in self.tg.updates(offset):
                        offset = update["update_id"] + 1
                        pool.submit(self.handle, update)
                except RuntimeError as exc:
                    log.warning("%s", exc)
                    time.sleep(5)


def main() -> None:
    from ..api.auth import get_users

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)        # httpx journalise les URL, donc le jeton du bot
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
    if not token:
        raise SystemExit("TELEGRAM_BOT_TOKEN absent : créez un bot avec @BotFather et placez le jeton dans .env.")
    try:
        links = parse_links(os.environ.get("TELEGRAM_LINKS", ""), get_users())
    except ValueError as exc:
        raise SystemExit(str(exc))
    log.info("bot démarré, %d compte(s) associé(s)", len(links))
    Bot(MaintiDocApi(os.environ.get("API_URL", "http://localhost:8000")), Telegram(token), links).run()


if __name__ == "__main__":
    main()
