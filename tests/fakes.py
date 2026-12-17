"""Faux composants partagés par les tests de l'agent et de l'API."""
import time

from maintidoc.agent.mcp_client import McpToolError
from maintidoc.schemas import AnswerOut, Citation

SPEC_QUESTION = ("Voici une photo du panneau de commande. Que signifie ce voyant orange sur la pompe P-101 ? "
                 "Consulte les dernières interventions et prépare un ticket si nécessaire.")
USER = {"id": "alice", "token": "tok-a", "groups": ["techniciens"], "sites": ["A"]}
HISTORY = [{"date": "2026-09-14", "technician": "M. Durand", "summary": "Alarme du voyant orange constatée."},
           {"date": "2026-05-02", "technician": "Mme Rossi", "summary": "Remplacement du filtre."}]
CITATION = Citation(document_id="manuel_pompe_p101", document_version="1.0", page=2, element_id="table_2_1",
                    type="table", excerpt="seuil 90 °C")


class FakeChain:
    def __init__(self, status="answered", delay=0.0, top_score=0.7):
        self.status, self.delay, self.top_score, self.calls = status, delay, top_score, []

    def answer(self, question, groups, family=None):
        self.calls.append((question, tuple(groups), family))
        time.sleep(self.delay)
        if self.status == "answered":
            return AnswerOut(status="answered", answer="Le seuil du voyant orange est de 90 °C.",
                             citations=[CITATION], meta={"top_score": self.top_score, "min_score": 0.62})
        if self.status == "needs_clarification":
            return AnswerOut(status="needs_clarification", answer="La signification n'est pas dans les sources.",
                             clarification_question="Quelle est la signification du voyant orange ?",
                             citations=[CITATION], meta={"top_score": self.top_score, "min_score": 0.62})
        return AnswerOut(status="abstained", answer="Aucune source suffisante.",
                         meta={"top_score": 0.3, "min_score": 0.62})


class FakeTools:
    def __init__(self, history=None, tickets=None, deny=False):
        self.history_data = HISTORY if history is None else history
        self.tickets_data = [] if tickets is None else tickets
        self.deny, self.calls, self.created, self.tokens = deny, [], [], []

    def history(self, eq):
        self.calls.append("history")
        if self.deny:
            raise McpToolError("access_denied", "Équipement introuvable ou accès refusé.")
        return self.history_data

    def open_tickets(self, eq):
        self.calls.append("open_tickets")
        return self.tickets_data

    def create_ticket(self, eq, title, description, token):
        self.calls.append("create_ticket")
        self.created.append((eq, title, description, token))
        return {"ticket_id": 42, "status": "open", "duplicate": False}


class FakeDraftChain:
    def __init__(self, output=None, exc=None):
        self.output, self.exc, self.calls, self.variables = output, exc, 0, []

    def invoke(self, variables):
        self.calls += 1
        self.variables.append(variables)
        if self.exc:
            raise self.exc
        return self.output
