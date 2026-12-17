
import logging
from functools import lru_cache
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
from . import auth
from . import agent_routes  # noqa: E402


log = logging.getLogger("maintidoc.api")

app = FastAPI(title="MaintiDoc", version="0.1.0")


class AskIn(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    equipment_family: str | None = None


@lru_cache(maxsize=1)
def get_chain() -> RagChain:
    return RagChain()


def figures_root() -> Path:
    return Path(settings.figures_dir).resolve()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=AnswerOut)
def ask(
    body: AskIn,
    user: dict = Depends(auth.current_user),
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
    user: dict = Depends(auth.current_user),
):
    """
    Recherche visuelle : une photo est comparée (CLIP)
    aux figures et schémas accessibles.
    """

    limit = settings.max_upload_mb * 1024 * 1024

    data = file.file.read(limit + 1)

    if len(data) > limit:
        raise HTTPException(
            status_code=413,
            detail=(
                f"Image trop volumineuse "
                f"(maximum {settings.max_upload_mb} Mo)."
            ),
        )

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