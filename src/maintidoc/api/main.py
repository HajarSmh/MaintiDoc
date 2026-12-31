import logging
from pathlib import Path

import httpx
import ollama
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from ..config import settings
from ..index import qdrant_store
from ..rag import retriever
from ..rag.chain import RagChain
from ..schemas import AnswerOut
from ..util import once
from ..versions import index_version
from . import agent_routes, auth, limits, observability
from .uploads import read_upload

log = logging.getLogger("maintidoc.api")

observability.setup_logging()
app = FastAPI(title="MaintiDoc", version="0.2.0")
app.middleware("http")(observability.observe)


class AskIn(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    equipment_family: str | None = None


@once
def get_chain() -> RagChain:
    from ..rag.evidence import EvidenceChecker
    from ..rag.reranker import get_reranker
    return RagChain(reranker=get_reranker(), evidence=EvidenceChecker() if settings.evidence_check else None)


def figures_root() -> Path:
    return Path(settings.figures_dir).resolve()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics", include_in_schema=False)
def metrics():
    """Format Prometheus. À n'exposer que sur le réseau interne (voir docker-compose.yml)."""
    return observability.metrics()


@app.get("/version")
def version(user: dict = Depends(auth.current_user)):
    """Versions en service : à noter avec chaque série de mesures, et à comparer après un retour en arrière."""
    return {"api": app.version, "llm_model": settings.llm_model, "vlm_model": settings.vlm_model if settings.enable_vlm else None,
            "embed_model": settings.embed_model, "answer_prompt": settings.answer_prompt,
            "reranker": settings.reranker_model or None, "evidence_check": settings.evidence_check,
            "index_version": index_version()}


@app.post("/ask", response_model=AnswerOut)
def ask(
    body: AskIn,
    user: dict = Depends(limits.limited_user),
    chain: RagChain = Depends(get_chain),
):
    try:
        result = chain.answer(
            body.question,
            user["groups"],
            body.equipment_family,
        )

    except httpx.ConnectError:
        raise HTTPException(
            status_code=503,
            detail="Le modèle local (Ollama) est injoignable. "
                   "Lancez Ollama (ollama serve) puis réessayez.",
        )

    except httpx.TimeoutException:
        raise HTTPException(
            status_code=504,
            detail="Le modèle local a dépassé le délai autorisé (LLM_TIMEOUT).",
        )

    except ollama.ResponseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Erreur du modèle local : {exc}",
        )

    observability.OUTCOMES.labels("question", result.status).inc()
    # Journal technique : aucun contenu de question ni de réponse.
    log.info(
        "ask user=%s status=%s top_score=%s latency_ms=%s cited=%s",
        user["id"],
        result.status,
        result.meta.get("top_score"),
        result.meta.get("latency_ms"),
        [f"{c.document_id}:p{c.page}" for c in result.citations],
    )

    return result


@app.get("/elements/{document_id}/{element_id}")
def open_element(
    document_id: str,
    element_id: str,
    user: dict = Depends(auth.current_user),
):
    payload = qdrant_store.get_element(
        document_id,
        element_id,
        user["groups"],
    )

    if payload is None:
        # 404 identique pour « inexistant » et « interdit ».
        raise HTTPException(
            status_code=404,
            detail="Élément introuvable.",
        )

    return {
        k: payload.get(k)
        for k in (
            "document_id",
            "document_version",
            "page",
            "element_id",
            "type",
            "text",
            "doc_title",
            "section",
        )
    } | {
        "has_image": bool(payload.get("image_uri"))
    }


@app.get("/elements/{document_id}/{element_id}/image")
def open_element_image(
    document_id: str,
    element_id: str,
    user: dict = Depends(auth.current_user),
):
    payload = qdrant_store.get_element(
        document_id,
        element_id,
        user["groups"],
    )

    if payload is None or not payload.get("image_uri"):
        raise HTTPException(
            status_code=404,
            detail="Image introuvable.",
        )

    path = Path(payload["image_uri"]).resolve()

    # Protection contre le path traversal.
    if not path.is_relative_to(figures_root()) or not path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Image introuvable.",
        )

    return FileResponse(path)


@app.post("/search/image")
def search_by_image(
    file: UploadFile = File(...),
    equipment_family: str | None = None,
    user: dict = Depends(limits.limited_user),
):
    """
    Recherche visuelle : une photo est comparée (CLIP)
    aux figures et schémas accessibles.
    """

    data = read_upload(file, settings.max_upload_mb)

    try:
        passages = retriever.retrieve_by_image(
            data,
            user["groups"],
            equipment_family,
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )

    log.info(
        "search_image user=%s results=%s",
        user["id"],
        len(passages),
    )

    return {
        "results": [
            {
                "document_id": p.payload["document_id"],
                "document_version": p.payload["document_version"],
                "page": p.payload["page"],
                "element_id": p.payload["element_id"],
                "type": p.payload["type"],
                "score": round(p.score, 3),
                "excerpt": (p.payload.get("text") or "")[:300] or None,
            }
            for p in passages
        ]
    }

app.include_router(agent_routes.router)