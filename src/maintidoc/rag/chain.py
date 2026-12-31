"""Chaîne RAG : récupération -> garde-fou de pertinence -> LLM -> vérification des références."""
import json
import os
import re
import time
from pathlib import Path

import yaml
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import ValidationError

from ..config import settings
from ..schemas import AnswerOut, Citation, LLMOut
from ..versions import index_version
from . import retriever, safety
from .citations import has_access, normalize_sid, unsupported_numbers

NO_SOURCE_MSG = "Aucune source accessible ne permet de répondre avec une pertinence suffisante."
MAX_LLM_ATTEMPTS = 2   # un seul essai de réparation du format (budget : 6 appels modèle par demande)


def load_prompt(name: str = "answer_v1") -> dict:
    return yaml.safe_load((Path(settings.prompts_dir) / f"{name}.yaml").read_text(encoding="utf-8"))


def _sanitize(text: str) -> str:
    """Empêche un passage de refermer la balise <source> et de sortir de son cadre."""
    return re.sub(r"</?\s*source", lambda m: m.group(0).replace("<", "&lt;"), text, flags=re.IGNORECASE)


def format_context(passages: list[retriever.Passage]) -> str:
    blocks = []
    for p in passages:
        d = p.payload
        title = d.get("doc_title") or d["document_id"]
        blocks.append(
            f'<source id="{p.sid}" document="{d["document_id"]}" page="{d["page"]}" type="{d["type"]}">\n'
            f"Document : {title}\n{_sanitize(retriever.passage_text(p))}\n</source>")
    return "\n\n".join(blocks)


def _extract_json(raw: str) -> str:
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
    if not raw.startswith("{") and "{" in raw and "}" in raw:
        raw = raw[raw.index("{"): raw.rindex("}") + 1]
    return raw


class RagChain:
    def __init__(self, llm=None, prompt_name: str | None = None, min_score: float | None = None,
                 reranker=None, evidence=None):
        """reranker / evidence : étapes facultatives (rag/reranker.py, rag/evidence.py), absentes si None."""
        if llm is None:
            from .llm import make_llm
            llm = make_llm()
        self.reranker, self.evidence = reranker, evidence
        cfg = load_prompt(prompt_name or settings.answer_prompt)
        self.prompt_version = cfg["version"]
        self.min_score = settings.min_score if min_score is None else min_score
        self.chain = (ChatPromptTemplate.from_messages([("system", cfg["system"]), ("human", cfg["user"])])
                      | llm | StrOutputParser())

    @property
    def max_llm_calls(self) -> int:
        """Nombre maximal d'appels au modèle pour une réponse (budget de l'agent)."""
        return MAX_LLM_ATTEMPTS + (1 if self.evidence else 0)

    # ------------------------------------------------------------------ API --
    def answer(self, question: str, user_groups: list[str], family: str | None = None) -> AnswerOut:
        t0 = time.perf_counter()
        if safety.risky(question):
            return self._abstain(safety.MESSAGE, {"prompt_version": self.prompt_version, "top_score": None,
                                                  "refused": "safety", "retrieved": []}, t0)
        pool = max(settings.rerank_candidates, settings.top_k) if self.reranker else settings.top_k
        text_passages = retriever.retrieve(question, user_groups, family, k=pool)
        meta = {
            "prompt_version": self.prompt_version, "llm_model": settings.llm_model,
            "embed_model": settings.embed_model, "min_score": self.min_score,
            "reranker": self.reranker.version if self.reranker else None, "index_version": index_version(),
            "evidence_prompt": self.evidence.version if self.evidence else None,
            "top_score": round(text_passages[0].score, 3) if text_passages else None,
            "retrieved": self._retrieved(text_passages),
        }
        # Le garde-fou d'abstention reste fondé sur le score TEXTE (les scores CLIP ne sont pas comparables).
        if not text_passages or text_passages[0].score < self.min_score:
            return self._abstain(NO_SOURCE_MSG, meta, t0)

        visual = retriever.corroborated(text_passages, retriever.retrieve_visual(question, user_groups, family))
        passages = retriever.fuse(text_passages, visual, k=pool)
        if self.reranker:       # le reclassement vient APRÈS la fusion et décide des passages transmis au modèle
            passages = self.reranker.rerank(question, passages, settings.top_k)
        meta["retrieved"] = self._retrieved(passages)

        ids = ", ".join(p.sid for p in passages)
        reminder, out = "", None
        for attempt in range(MAX_LLM_ATTEMPTS):
            raw = self.chain.invoke({"context": format_context(passages), "question": question + reminder})
            if os.getenv("LLM_DEBUG") == "1":   # diagnostic local : peut contenir du contenu de documents
                meta["llm_raw"] = raw[:1500]
            try:
                out = LLMOut.model_validate_json(_extract_json(raw))
            except (ValidationError, json.JSONDecodeError):
                out, reminder = None, "\n\nRappel : réponds uniquement avec le format JSON demandé."
                continue
            if out.status == "answered" and not self._resolve(out, passages, user_groups)[0]:
                # Réponse sans référence exploitable : une seule relance, avec les identifiants exacts.
                reminder = (f"\n\nRappel : le champ sources doit contenir au moins un identifiant exact "
                            f"parmi {ids}, tel qu'il figure dans les balises source.")
                continue
            break
        if out is None:
            return self._abstain("La réponse du modèle n'a pas pu être validée.", meta, t0)
        return self._verify(out, passages, question, user_groups, meta, t0)

    @staticmethod
    def _retrieved(passages) -> list[dict]:
        return [dict(sid=p.sid, document_id=p.payload["document_id"], page=p.payload["page"],
                     element_id=p.payload["element_id"], type=p.payload["type"], modality=p.modality,
                     score=round(p.score, 3),
                     **({} if p.rerank_score is None else {"rerank_score": round(p.rerank_score, 4)})) for p in passages]

    @staticmethod
    def _resolve(out: LLMOut, passages, user_groups):
        """Associe les identifiants cités par le LLM aux passages récupérés et accessibles."""
        by_sid = {p.sid: p for p in passages}
        valid, dropped = [], []
        for raw in dict.fromkeys(out.sources):
            sid = normalize_sid(raw)
            p = by_sid.get(sid) if sid else None
            if p is None:
                dropped.append(raw)
            elif has_access(p.payload, user_groups) and p not in valid:
                valid.append(p)
        return valid, dropped

    # --------------------------------------------------------------- interne --
    def _verify(self, out: LLMOut, passages, question, user_groups, meta, t0) -> AnswerOut:
        valid, dropped = self._resolve(out, passages, user_groups)
        meta["llm_sources_raw"] = list(out.sources)   # identifiants seulement, aucun contenu
        meta["dropped_sources"] = dropped

        if out.status == "insufficient_evidence":
            return self._abstain(out.answer, meta, t0, uncertainties=out.uncertainties)
        if out.status == "needs_clarification":
            return self._finish(AnswerOut(
                status="needs_clarification", answer=out.answer, citations=self._cites(valid),
                uncertainties=out.uncertainties,
                clarification_question=out.clarification_question or "Pouvez-vous préciser votre demande ?"),
                meta, t0)

        if not valid:
            return self._abstain("Réponse écartée : aucune référence valide parmi les sources récupérées.",
                                 meta, t0)
        allowed = question + "\n" + "\n".join(
            f"{p.payload.get('doc_title') or ''} {p.payload['document_id']} {retriever.passage_text(p)}" for p in valid)
        bad = unsupported_numbers(out.answer, allowed)
        if bad:
            return self._abstain(
                "La réponse générée n'a pas pu être vérifiée par les sources citées ; elle n'est pas affichée.",
                meta, t0, uncertainties=[f"Valeurs absentes des sources citées : {', '.join(bad)}"])
        uncertainties = list(out.uncertainties)
        if self.evidence:
            verdict = self.evidence.check(question, out.answer, format_context(valid))
            meta["evidence_supported"] = verdict.supported if verdict else None
            if verdict is None:
                uncertainties.append("Le contrôle automatique du soutien par les sources n'a pas abouti.")
            elif not verdict.supported:
                return self._abstain("Réponse écartée : les sources citées ne soutiennent pas toutes ses affirmations.",
                                     meta, t0, uncertainties=["Consultez directement les documents récupérés."])
        return self._finish(AnswerOut(status="answered", answer=out.answer, citations=self._cites(valid),
                                      uncertainties=uncertainties), meta, t0)

    @staticmethod
    def _cites(passages) -> list[Citation]:
        return [Citation(document_id=p.payload["document_id"], document_version=p.payload["document_version"],
                         page=p.payload["page"], element_id=p.payload["element_id"], type=p.payload["type"],
                         excerpt=(p.payload.get("text") or "")[:300] or None) for p in passages]

    def _abstain(self, message, meta, t0, uncertainties=None) -> AnswerOut:
        return self._finish(AnswerOut(status="abstained", answer=message,
                                      uncertainties=uncertainties or []), meta, t0)

    @staticmethod
    def _finish(result: AnswerOut, meta, t0) -> AnswerOut:
        meta["latency_ms"] = round((time.perf_counter() - t0) * 1000)
        result.meta = meta
        return result
