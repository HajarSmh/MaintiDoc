"""Routes de l'agent : question + historique + brouillon de ticket, puis approbation humaine.

POST /agent/ask      lance le workflow ; peut répondre « awaiting_approval » avec un brouillon de ticket
POST /agent/ask/photo  même demande, accompagnée d'une photo (formulaire multipart) analysée par le VLM
POST /agent/approve  l'utilisateur approuve l'empreinte EXACTE du contenu qu'il a lu -> jeton -> création via MCP
POST /agent/edit     l'utilisateur modifie le brouillon -> nouvelle empreinte -> nouvelle approbation nécessaire
POST /agent/cancel   abandonne le brouillon
GET  /equipment/{id}/history, /equipment/{id}/tickets   (commandes /history et /tickets)
"""
import hmac
import logging
import threading
import time
import uuid

import httpx
import ollama
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from ..agent.graph import Agent, build_agent
from ..agent.mcp_client import McpToolError, default_tools_factory
from ..config import settings
from ..maintenance import approval
from ..schemas import Citation
from ..util import once
from ..vision.analyzer import prepare_image
from . import auth, limits, observability
from .uploads import read_upload

approval.ensure_secret()        # le secret d'approbation vient de l'environnement ; à défaut, secret éphémère
log = logging.getLogger("maintidoc.agent")
router = APIRouter()

_RUNS: dict[str, dict] = {}      # run_id -> propriétaire, empreinte du brouillon en attente, état
_LOCK = threading.Lock()
_HTTP_STATUS = {"access_denied": 403, "invalid_input": 422, "unauthenticated": 401, "unavailable": 503}


class AgentAskIn(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    equipment_family: str | None = None


class ProposedTicket(BaseModel):
    equipment_id: str
    title: str
    description: str
    sources: list[dict] = Field(default_factory=list)
    content_hash: str


class AgentOut(BaseModel):
    run_id: str
    status: str            # answered | needs_clarification | abstained | awaiting_approval | ticket_created | cancelled | error | ...
    answer: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    clarification_question: str | None = None
    equipment_id: str | None = None
    visual: dict | None = None         # observation typée de la photo : ni diagnostic, ni source
    history: list[dict] | None = None
    open_tickets: list[dict] | None = None
    proposed_action: ProposedTicket | None = None
    ticket: dict | None = None
    notes: list[str] = Field(default_factory=list)
    budgets: dict = Field(default_factory=dict)


class ApproveIn(BaseModel):
    run_id: str
    content_hash: str = Field(min_length=64, max_length=64)


class EditIn(BaseModel):
    run_id: str
    title: str = Field(max_length=500)
    description: str = Field(max_length=5000)


class CancelIn(BaseModel):
    run_id: str


@once
def get_agent() -> Agent:
    from ..agent.ticket import make_draft_chain
    from ..vision.analyzer import VisionAnalyzer
    from . import main
    return build_agent(main.get_chain(), default_tools_factory, draft_chain=make_draft_chain(),
                       vision=VisionAnalyzer() if settings.enable_vlm else None)


def get_tools_factory():
    return default_tools_factory


# ------------------------------------------------------------------ utilitaires ---
def _respond(run_id: str, user: dict, result: dict) -> AgentOut:
    interrupts = result.get("__interrupt__")
    answer = result.get("answer") or {}
    proposed, status = None, result.get("status", "answered")
    with _LOCK:
        if interrupts:
            draft = interrupts[0].value["draft"]
            proposed, status = ProposedTicket(**draft), "awaiting_approval"
            _RUNS[run_id] = {"user_id": user["id"], "equipment_id": draft["equipment_id"],
                             "draft_hash": draft["content_hash"], "state": "pending", "created": time.time()}
        elif run_id in _RUNS:
            _RUNS[run_id]["state"] = "done"
    return AgentOut(
        run_id=run_id, status=status, answer=answer.get("answer") or result.get("message"),
        citations=answer.get("citations", []), uncertainties=answer.get("uncertainties", []),
        clarification_question=result.get("clarification_question"), equipment_id=result.get("equipment_id"),
        visual=result.get("visual"), history=result.get("history"), open_tickets=result.get("open_tickets"), proposed_action=proposed,
        ticket=result.get("ticket"), notes=result.get("notes", []),
        budgets={"mcp_calls": result.get("mcp_calls", 0), "llm_calls": result.get("llm_calls", 0),
                 "auto_seconds": round(result.get("auto_elapsed", 0.0), 2)})


def _claim(run_id: str, user: dict, expected_hash: str | None = None) -> dict:
    """Prend la main sur un brouillon en attente (une seule décision possible), après les contrôles."""
    with _LOCK:
        run = _RUNS.get(run_id)
        if run is None or run["user_id"] != user["id"]:      # inexistant ou à un autre : même réponse
            raise HTTPException(status_code=404, detail="Demande introuvable.")
        if run["state"] != "pending":
            raise HTTPException(status_code=409, detail="Cette demande a déjà été traitée.")
        if time.time() - run["created"] > settings.approval_ttl_s:
            run["state"] = "done"
            raise HTTPException(status_code=410, detail="La proposition a expiré : relancez la demande.")
        if expected_hash is not None and not hmac.compare_digest(expected_hash, run["draft_hash"]):
            raise HTTPException(status_code=409, detail="Le contenu du ticket a changé depuis votre lecture : "
                                                        "relisez-le et approuvez à nouveau.")
        run["state"] = "processing"
        return dict(run)


def _release(run_id: str) -> None:
    with _LOCK:
        if run_id in _RUNS and _RUNS[run_id]["state"] == "processing":
            _RUNS[run_id]["state"] = "pending"


def _llm_errors(call):
    try:
        return call()
    except httpx.ConnectError:
        raise HTTPException(status_code=503, detail="Le modèle local (Ollama) est injoignable. "
                                                    "Lancez Ollama (ollama serve) puis réessayez.")
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="Le modèle local a dépassé le délai autorisé (LLM_TIMEOUT).")
    except ollama.ResponseError as exc:
        raise HTTPException(status_code=502, detail=f"Erreur du modèle local : {exc}")


# ----------------------------------------------------------------------- routes ---
def _ask(question: str, family: str | None, user: dict, agent: Agent, photo: bytes | None = None) -> AgentOut:
    run_id = uuid.uuid4().hex
    extra = {} if photo is None else {"photo": photo}
    result = _llm_errors(lambda: agent.start(run_id, question, user, family, **extra))
    out = _respond(run_id, user, result)
    observability.OUTCOMES.labels("agent", out.status).inc()
    observability.TOOL_CALLS.inc(out.budgets["mcp_calls"])
    observability.MODEL_CALLS.inc(out.budgets["llm_calls"])
    log.info("agent_ask user=%s run=%s status=%s mcp=%s llm=%s", user["id"], run_id, out.status,
             out.budgets["mcp_calls"], out.budgets["llm_calls"])
    return out


@router.post("/agent/ask", response_model=AgentOut)
def agent_ask(body: AgentAskIn, user: dict = Depends(limits.limited_user), agent: Agent = Depends(get_agent)):
    return _ask(body.question, body.equipment_family, user, agent)


@router.post("/agent/ask/photo", response_model=AgentOut)
def agent_ask_photo(question: str = Form(min_length=3, max_length=1000), equipment_family: str | None = Form(default=None),
                    file: UploadFile = File(...), user: dict = Depends(limits.limited_user),
                    agent: Agent = Depends(get_agent)):
    """La photo est validée, réduite, débarrassée de ses métadonnées, analysée, puis oubliée."""
    data = read_upload(file, settings.max_upload_mb)
    try:
        photo = prepare_image(data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return _ask(question, equipment_family, user, agent, photo)


@router.post("/agent/approve", response_model=AgentOut)
def agent_approve(body: ApproveIn, user: dict = Depends(auth.current_user), agent: Agent = Depends(get_agent)):
    run = _claim(body.run_id, user, expected_hash=body.content_hash)
    try:
        # Le jeton lie l'utilisateur ET le contenu exact lu : le LLM ne peut ni l'émettre ni le modifier.
        token = approval.issue_token(user["id"], run["equipment_id"], run["draft_hash"], settings.approval_ttl_s)
        result = agent.resume(body.run_id, {"action": "approve", "token": token}, user["token"])
    except Exception:
        _release(body.run_id)
        raise
    out = _respond(body.run_id, user, result)
    log.info("agent_approve user=%s run=%s equipment=%s status=%s", user["id"], body.run_id, run["equipment_id"], out.status)
    return out


@router.post("/agent/edit", response_model=AgentOut)
def agent_edit(body: EditIn, user: dict = Depends(auth.current_user), agent: Agent = Depends(get_agent)):
    _claim(body.run_id, user)
    try:
        result = agent.resume(body.run_id, {"action": "edit", "title": body.title, "description": body.description},
                              user["token"])
    except Exception:
        _release(body.run_id)
        raise
    return _respond(body.run_id, user, result)


@router.post("/agent/cancel", response_model=AgentOut)
def agent_cancel(body: CancelIn, user: dict = Depends(auth.current_user), agent: Agent = Depends(get_agent)):
    _claim(body.run_id, user)
    try:
        result = agent.resume(body.run_id, {"action": "cancel"}, user["token"])
    except Exception:
        _release(body.run_id)
        raise
    return _respond(body.run_id, user, result)


def _equipment_call(method: str, equipment_id: str, user: dict, factory):
    try:
        return {"equipment_id": equipment_id, "items": getattr(factory(user["token"]), method)(equipment_id)}
    except McpToolError as exc:
        raise HTTPException(status_code=_HTTP_STATUS.get(exc.code, 502), detail=exc.message)


@router.get("/equipment/{equipment_id}/history")
def equipment_history(equipment_id: str, user: dict = Depends(auth.current_user), factory=Depends(get_tools_factory)):
    return _equipment_call("history", equipment_id, user, factory)


@router.get("/equipment/{equipment_id}/tickets")
def equipment_tickets(equipment_id: str, user: dict = Depends(auth.current_user), factory=Depends(get_tools_factory)):
    return _equipment_call("open_tickets", equipment_id, user, factory)
