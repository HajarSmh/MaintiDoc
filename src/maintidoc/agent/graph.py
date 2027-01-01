"""Workflow agentique LangGraph.

 vérifier les accès -> regarder la photo (VLM) -> analyser la demande -> rechercher les sources -> consulter l'historique (MCP)
 -> construire la réponse -> [préparer un ticket -> ATTENDRE L'APPROBATION HUMAINE -> créer le ticket (MCP)]

Garde-fous structurels :
- seul le nœud `create_ticket`, atteint uniquement après l'interruption humaine, peut créer un ticket, et il exige le
  jeton d'approbation (que seule l'API peut émettre) ; le serveur MCP le revérifie ;
- budgets par demande : appels MCP, appels au modèle, temps de traitement automatique (l'attente humaine n'en fait pas partie) ;
- les outils sont appelés par le code, jamais sur décision du LLM : une instruction cachée dans un document ou dans une
  réponse d'outil ne peut déclencher aucun appel ;
- la photo n'entre jamais dans l'état : seule son observation typée (vision/analyzer.py) y figure.
"""
import functools
import time
from typing import TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from ..config import settings
from ..rag import safety
from ..rag.chain import MAX_LLM_ATTEMPTS
from ..vision import merge as merge_mod
from ..vision.analyzer import VisionError
from . import intent as intent_mod
from . import ticket as ticket_mod
from .mcp_client import McpToolError

EQUIPMENT_QUESTION = "Pour quel équipement ? Indiquez son modèle (exemple : P-101 ou C-201)."


class AgentState(TypedDict, total=False):
    question: str
    user: dict                       # id, groupes, sites : jamais le jeton
    family: str | None
    equipment_id: str | None
    want_history: bool
    want_open_tickets: bool
    want_ticket: bool
    conditional: bool
    query: str                       # question documentaire, complétée par la photo
    visual: dict | None              # observation typée de la photo
    answer: dict | None
    history: list | None
    open_tickets: list | None
    mcp_error: bool
    notes: list[str]
    mcp_calls: int
    llm_calls: int
    auto_elapsed: float
    status: str
    message: str
    clarification_question: str | None
    want_draft: bool
    draft: dict | None
    edits: int
    decision: dict | None
    ticket: dict | None
    halt: bool


def _step(fn):
    """Nœud automatique : no-op si la demande est arrêtée, contrôle et mesure le temps de traitement automatique."""
    @functools.wraps(fn)
    def wrapper(state: AgentState, config: RunnableConfig):
        if state.get("halt"):
            return {}
        if state.get("auto_elapsed", 0.0) > settings.max_auto_seconds:
            return {"halt": True, "status": "budget_exceeded",
                    "message": "Le délai de traitement automatique est dépassé : la demande est interrompue."}
        started = time.perf_counter()
        out = dict(fn(state, config) or {})
        out["auto_elapsed"] = state.get("auto_elapsed", 0.0) + (time.perf_counter() - started)
        return out
    return wrapper


def _clarify(message: str) -> dict:
    return {"halt": True, "status": "needs_clarification", "message": message, "clarification_question": EQUIPMENT_QUESTION}


def decide_draft(state: AgentState) -> tuple[bool, str | None]:
    """Faut-il préparer un ticket ? Retourne (oui/non, motif lisible quand la réponse est non)."""
    if not (state.get("want_ticket") and state.get("equipment_id")):
        return False, None
    if state.get("mcp_error"):
        return False, "Ticket non préparé : l'historique ou les tickets de l'équipement n'ont pas pu être consultés."
    if state.get("conditional") and state.get("open_tickets"):
        # « si nécessaire » : on n'évite que le doublon. Un problème que la documentation ne résout pas justifie au
        # contraire un ticket ; l'utilisateur relit, modifie et approuve (ou annule) le brouillon.
        ids = ", ".join(f"#{t['id']}" for t in state["open_tickets"])
        return False, f"Ticket non préparé : un ticket est déjà ouvert pour cet équipement ({ids})."
    return True, None


def build_agent(chain, tools_factory, draft_chain=None, checkpointer=None, vision=None) -> "Agent":
    """chain : RagChain ; tools_factory(jeton_utilisateur) -> outils MCP ; draft_chain : LLM de rédaction (optionnel) ;
    vision : VisionAnalyzer (optionnel)."""
    answer_cost = getattr(chain, "max_llm_calls", MAX_LLM_ATTEMPTS)

    def tools_for(config: RunnableConfig):
        return tools_factory(config["configurable"]["user_token"])

    @_step
    def check_access(state, config):
        user = state.get("user") or {}
        if not user.get("id") or not user.get("groups"):
            return {"halt": True, "status": "denied", "message": "Utilisateur non autorisé."}
        return {}

    @_step
    def look(state, config):
        photo = config["configurable"].get("photo")
        if photo is None:
            return {}
        notes = list(state.get("notes", []))
        if vision is None:
            return {"notes": notes + ["Photo non analysée : l'analyse d'image est désactivée."]}
        calls = state.get("llm_calls", 0) + 1
        try:
            return {"visual": vision.analyze(photo).model_dump(), "llm_calls": calls}
        except VisionError as exc:
            return {"notes": notes + [f"Photo non prise en compte : {exc}."], "llm_calls": calls}

    @_step
    def analyze(state, config):
        if safety.risky(state["question"]):
            return {"halt": True, "status": "abstained", "message": safety.MESSAGE}
        found = intent_mod.analyze_request(state["question"])
        out = {"equipment_id": found.equipment_id, "family": state.get("family") or found.family,
               "want_history": found.want_history, "want_open_tickets": found.want_open_tickets,
               "want_ticket": found.want_ticket, "conditional": found.conditional}
        if found.ambiguous:
            return out | _clarify("Plusieurs équipements sont cités : " + ", ".join(found.candidates) + ".")
        if state.get("visual"):
            merged = merge_mod.merge(state["question"], found, state["visual"])
            out |= {"equipment_id": merged.equipment_id, "query": merged.query,
                    "notes": list(state.get("notes", [])) + merged.notes}
            if merged.equipment_id:
                out["family"] = state.get("family") or intent_mod.FAMILY.get(merged.equipment_id[0])
            if merged.clarify:
                message, asked = merged.clarify
                return out | {"halt": True, "status": "needs_clarification", "message": message,
                              "clarification_question": asked}
            return out
        if (found.want_history or found.want_open_tickets or found.want_ticket) and not found.equipment_id:
            return out | _clarify("Aucun équipement n'est identifié dans votre demande.")
        return out

    @_step
    def search(state, config):
        if settings.max_llm_calls - state.get("llm_calls", 0) < answer_cost:
            return {"halt": True, "status": "budget_exceeded", "message": "Budget d'appels au modèle atteint."}
        # La recherche ne reçoit que la partie documentaire : « consulte l'historique, prépare un ticket » la fausserait.
        answer = chain.answer(state.get("query") or intent_mod.documentary_query(state["question"]),
                              state["user"]["groups"], state.get("family"))
        meta = answer.meta or {}
        called_llm = not meta.get("llm_skipped") and meta.get("top_score") is not None and meta["top_score"] >= meta.get("min_score", 0.0)
        return {"answer": answer.model_dump(mode="json"),
                "llm_calls": state.get("llm_calls", 0) + (answer_cost if called_llm else 0)}

    @_step
    def consult(state, config):
        eq, ticket_wanted = state.get("equipment_id"), state.get("want_ticket")
        need_history = state.get("want_history") or ticket_wanted
        need_tickets = state.get("want_open_tickets") or ticket_wanted
        if not eq or not (need_history or need_tickets):
            return {}
        tools, notes, calls, out = tools_for(config), list(state.get("notes", [])), state.get("mcp_calls", 0), {}
        reserve = 1 if ticket_wanted else 0          # un appel reste disponible pour la création du ticket
        for label, needed, method, key in (("Historique", need_history, "history", "history"),
                                           ("Tickets ouverts", need_tickets, "open_tickets", "open_tickets")):
            if not needed:
                continue
            if calls + 1 > settings.max_mcp_calls - reserve:
                notes.append(f"{label} non consulté : budget d'appels MCP atteint.")
                out["mcp_error"] = True
                continue
            calls += 1
            try:
                out[key] = getattr(tools, method)(eq)
            except McpToolError as exc:
                notes.append(f"{label} indisponible : {exc.message}")
                out["mcp_error"] = True
        return out | {"notes": notes, "mcp_calls": calls}

    @_step
    def compose(state, config):
        answer = dict(state["answer"])
        out = {"status": answer["status"], "message": answer["answer"],
               "clarification_question": answer.get("clarification_question")}
        if answer["status"] == "needs_clarification" and state.get("equipment_id"):
            # L'équipement est identifié : demander « lequel ? » n'a pas de sens. Le modèle ne sait pas répondre avec les
            # sources trouvées, ce qui est une abstention (et non une question à l'utilisateur).
            answer.update(status="abstained", clarification_question=None,
                          answer="Les sources disponibles ne permettent pas de répondre de façon établie à cette question.")
            out.update(status="abstained", message=answer["answer"], clarification_question=None, answer=answer)
        if answer["status"] == "abstained" and not state.get("equipment_id") and not state.get("family"):
            out.update(status="needs_clarification", clarification_question=EQUIPMENT_QUESTION,
                       message="Je n'ai pas trouvé de source suffisante pour cette question, sans équipement précis.")
        want, reason = decide_draft(state)
        out["want_draft"] = want
        if reason:
            out["notes"] = list(state.get("notes", [])) + [reason]
        return out

    @_step
    def draft(state, config):
        use_llm = draft_chain is not None and state.get("llm_calls", 0) + 1 <= settings.max_llm_calls
        proposal, attempted = ticket_mod.build_draft(
            draft_chain if use_llm else None, state["equipment_id"], state["question"], state.get("answer"),
            state.get("history"), state.get("open_tickets"),
            observation=merge_mod.describe(state["visual"]) if state.get("visual") else None)
        return {"draft": proposal, "status": "awaiting_approval", "llm_calls": state.get("llm_calls", 0) + int(attempted)}

    def approval(state, config):
        # Pause : rien n'est exécuté avant la décision humaine (le nœud est rejoué à la reprise).
        decision = interrupt({"draft": state["draft"], "equipment_id": state["equipment_id"]})
        return {"decision": decision}

    def apply_edit(state, config):
        """Modification par l'utilisateur : nouveau contenu, nouvelle empreinte, donc NOUVELLE approbation."""
        decision, notes = state["decision"], list(state.get("notes", []))
        edits = state.get("edits", 0)
        title, description = decision.get("title"), decision.get("description")
        if edits >= settings.max_draft_edits:
            notes.append("Nombre maximal de modifications atteint : approuvez ou annulez ce brouillon.")
        elif not (isinstance(title, str) and isinstance(description, str) and title.strip() and description.strip()):
            notes.append("Modification refusée : le titre et la description doivent être renseignés.")
        else:
            new = ticket_mod.make_draft(state["equipment_id"], title, description, state["draft"]["sources"])
            return {"draft": new, "edits": edits + 1, "decision": None, "notes": notes}
        return {"decision": None, "notes": notes}

    def create_ticket(state, config):
        token = (state.get("decision") or {}).get("token")
        if not token:
            return {"status": "error", "message": "Approbation manquante : aucun ticket n'a été créé."}
        if state.get("mcp_calls", 0) >= settings.max_mcp_calls:
            return {"status": "error", "message": "Budget d'appels MCP atteint : aucun ticket n'a été créé."}
        proposal = state["draft"]
        calls = state.get("mcp_calls", 0) + 1
        try:
            created = tools_for(config).create_ticket(proposal["equipment_id"], proposal["title"],
                                                      proposal["description"], token)
        except McpToolError as exc:
            return {"status": "error", "message": f"Création refusée : {exc.message}", "mcp_calls": calls}
        return {"status": "ticket_created", "ticket": created, "mcp_calls": calls,
                "message": f"Ticket #{created['ticket_id']} créé pour {proposal['equipment_id']}."}

    def cancel(state, config):
        return {"status": "cancelled", "message": "Création du ticket annulée : rien n'a été enregistré."}

    def after_compose(state):
        return "draft" if state.get("want_draft") and not state.get("halt") else END

    def after_approval(state):
        return {"approve": "create_ticket", "edit": "apply_edit"}.get((state.get("decision") or {}).get("action"), "cancel")

    builder = StateGraph(AgentState)
    for name, fn in (("check_access", check_access), ("look", look), ("analyze", analyze), ("search", search), ("consult", consult),
                     ("compose", compose), ("draft", draft), ("approval", approval), ("apply_edit", apply_edit),
                     ("create_ticket", create_ticket), ("cancel", cancel)):
        builder.add_node(name, fn)
    builder.add_edge(START, "check_access")
    for a, b in (("check_access", "look"), ("look", "analyze"), ("analyze", "search"), ("search", "consult"), ("consult", "compose"),
                 ("draft", "approval"), ("apply_edit", "approval"), ("create_ticket", END), ("cancel", END)):
        builder.add_edge(a, b)
    builder.add_conditional_edges("compose", after_compose, {"draft": "draft", END: END})
    builder.add_conditional_edges("approval", after_approval,
                                  {"create_ticket": "create_ticket", "apply_edit": "apply_edit", "cancel": "cancel"})
    return Agent(builder.compile(checkpointer=checkpointer or MemorySaver()))


class Agent:
    def __init__(self, graph):
        self.graph = graph

    @staticmethod
    def _config(run_id: str, user_token: str) -> dict:
        return {"configurable": {"thread_id": run_id, "user_token": user_token}}

    def start(self, run_id: str, question: str, user: dict, family: str | None = None,
              photo: bytes | None = None) -> dict:
        """photo : JPEG déjà validé et nettoyé (vision.analyzer.prepare_image) ; elle n'est pas conservée."""
        safe_user = {"id": user["id"], "groups": list(user.get("groups", [])), "sites": list(user.get("sites", []))}
        state = {"question": question, "user": safe_user, "family": family, "notes": [],
                 "mcp_calls": 0, "llm_calls": 0, "auto_elapsed": 0.0, "edits": 0}
        config = self._config(run_id, user["token"])
        if photo is not None:
            config["configurable"]["photo"] = photo
        return self.graph.invoke(state, config)

    def resume(self, run_id: str, decision: dict, user_token: str) -> dict:
        return self.graph.invoke(Command(resume=decision), self._config(run_id, user_token))
