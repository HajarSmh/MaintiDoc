"""Contrôle du soutien réel : une seconde lecture par le LLM, qui ne voit que la réponse et les sources citées.

Complète le contrôle des nombres (rag/citations.py), qui vérifie leur présence et non leur sens. Activé par
EVIDENCE_CHECK=1. Un contrôle inexploitable n'est jamais compté comme un accord : il est signalé dans les incertitudes.
"""
import json

from pydantic import BaseModel, Field, ValidationError


class EvidenceOut(BaseModel):
    supported: bool
    unsupported_claims: list[str] = Field(default_factory=list)


class EvidenceChecker:
    def __init__(self, llm=None, prompt_name: str = "evidence_check_v1"):
        from langchain_core.output_parsers import StrOutputParser
        from langchain_core.prompts import ChatPromptTemplate

        from .chain import load_prompt
        if llm is None:
            from .llm import make_llm
            schema = EvidenceOut.model_json_schema()
            schema["required"] = list(schema["properties"])
            llm = make_llm(schema)
        cfg = load_prompt(prompt_name)
        self.version = cfg["version"]
        self.chain = (ChatPromptTemplate.from_messages([("system", cfg["system"]), ("human", cfg["user"])])
                      | llm | StrOutputParser())

    def check(self, question: str, answer: str, context: str) -> EvidenceOut | None:
        """None si la sortie du modèle n'est pas exploitable."""
        from .chain import _extract_json
        raw = self.chain.invoke({"context": context, "question": question.replace("<", "&lt;"),
                                 "answer": answer.replace("<", "&lt;")})
        try:
            return EvidenceOut.model_validate_json(_extract_json(raw))
        except (ValidationError, json.JSONDecodeError):
            return None
