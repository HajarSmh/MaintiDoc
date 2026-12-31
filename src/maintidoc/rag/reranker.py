"""Reranker (cross-encoder) : reclasse les candidats de la recherche en lisant question ET passage ensemble.

RERANKER_MODEL vide : étape absente. Sinon, nom Hugging Face (modèle d'origine) ou dossier produit par
scripts/train_reranker.py (modèle adapté). Le score cosinus d'origine est conservé : l'abstention repose toujours dessus.
"""
import json
from pathlib import Path

from ..config import settings
from ..schemas import linearize_table
from ..util import once

BASE_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"     # multilingue (dont français), licence Apache 2.0
MAX_LENGTH = 256


def candidate_text(payload: dict) -> str:
    """Même mise en forme qu'à l'indexation (Element.embed_text) : le passage dit de quel équipement il parle."""
    head = [payload.get("doc_title") or payload["document_id"]]
    if payload.get("section"):
        head.append(payload["section"])
    if payload.get("equipment_family"):
        head.append(f"famille {payload['equipment_family']}")
    head.append(f"page {payload['page']}")
    text = payload.get("text") or ""
    return " | ".join(head) + "\n" + (linearize_table(text) if payload.get("type") == "table" else text)


def model_version(name: str) -> str:
    info = Path(name) / "maintidoc_version.json"
    return json.loads(info.read_text(encoding="utf-8"))["version"] if info.is_file() else name


class Reranker:
    def __init__(self, name: str, model=None):
        self.version = model_version(name)
        if model is None:
            from sentence_transformers import CrossEncoder
            model = CrossEncoder(name, max_length=MAX_LENGTH, device="cpu")
        self.model = model

    def scores(self, question: str, payloads: list[dict]) -> list[float]:
        if not payloads:
            return []
        pairs = [(question, candidate_text(p)) for p in payloads]
        return [float(s) for s in self.model.predict(pairs, batch_size=16, show_progress_bar=False)]

    def rerank(self, question: str, passages: list, k: int) -> list:
        scored = sorted(zip(self.scores(question, [p.payload for p in passages]), passages), key=lambda x: -x[0])[:k]
        out = []
        for i, (score, p) in enumerate(scored, start=1):
            p.sid, p.rerank_score = f"S{i}", score
            out.append(p)
        return out


@once
def get_reranker() -> Reranker | None:
    return Reranker(settings.reranker_model) if settings.reranker_model else None
