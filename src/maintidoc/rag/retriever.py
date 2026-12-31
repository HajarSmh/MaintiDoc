"""Recherche sémantique : texte (BGE-M3) + images (CLIP), fusionnées par Reciprocal Rank Fusion."""
from dataclasses import dataclass

from ..config import settings
from ..index import embedder, qdrant_store

NO_CAPTION = "(figure sans légende textuelle : le contenu visuel n'est pas transmis au modèle)"


@dataclass
class Passage:
    sid: str            # identifiant court présenté au LLM : S1, S2...
    score: float        # score de la modalité d'origine (cosinus texte ou CLIP : non comparables)
    payload: dict
    modality: str = "text"   # "text", "image" ou "text+image"
    rerank_score: float | None = None


def passage_text(p: Passage) -> str:
    return (p.payload.get("text") or "").strip() or NO_CAPTION


def _key(p: Passage) -> tuple[str, str]:
    return p.payload["document_id"], p.payload["element_id"]


def retrieve(question: str, user_groups: list[str], family: str | None = None,
             k: int | None = None) -> list[Passage]:
    """Recherche textuelle filtrée par droits d'accès, dédoublonnée, limitée à k passages."""
    k = k or settings.top_k
    hits = qdrant_store.search(embedder.embed([question])[0], user_groups, family, limit=k * 2)
    seen, out = set(), []
    for h in hits:
        p = h.payload
        text = (p.get("text") or "").strip()
        key = (p["document_id"], p["page"], text)
        if not text or key in seen:   # une légende apparaît à la fois en paragraphe et en figure
            continue
        seen.add(key)
        out.append(Passage(sid=f"S{len(out) + 1}", score=h.score, payload=p))
        if len(out) == k:
            break
    return out


def _image_search(vector: list[float], user_groups, family, k) -> list[Passage]:
    if not settings.enable_images or not qdrant_store.collection_exists(settings.image_collection):
        return []
    hits = qdrant_store.search(vector, user_groups, family, limit=k, collection=settings.image_collection)
    return [Passage(sid="", score=h.score, payload=h.payload, modality="image")
            for h in hits if h.score >= settings.image_min_score]


def retrieve_visual(question: str, user_groups: list[str], family: str | None = None,
                    k: int | None = None) -> list[Passage]:
    """Texte -> images : la question (en français) est encodée par le modèle texte CLIP multilingue."""
    if not settings.enable_images or not qdrant_store.collection_exists(settings.image_collection):
        return []
    from ..index import clip_embedder
    return _image_search(clip_embedder.embed_texts([question])[0], user_groups, family,
                         k or settings.image_top_k)


def retrieve_by_image(image_bytes: bytes, user_groups: list[str], family: str | None = None,
                      k: int = 5) -> list[Passage]:
    """Image -> images : une photo envoyée par l'utilisateur est comparée aux figures indexées.

    Lève ValueError si l'image est illisible ou trop grande."""
    from ..index import clip_embedder
    vector = clip_embedder.embed_image_bytes(image_bytes)
    return _image_search(vector, user_groups, family, k)


def fuse(text: list[Passage], visual: list[Passage], k: int | None = None) -> list[Passage]:
    """Reciprocal Rank Fusion des deux classements. Un élément présent dans les deux est renforcé."""
    k = k or settings.top_k
    if not visual:
        return text[:k]
    rrf_k = 60
    scores: dict[tuple[str, str], float] = {}
    by_key: dict[tuple[str, str], Passage] = {}
    for rank, p in enumerate(text, start=1):
        scores[_key(p)] = scores.get(_key(p), 0.0) + 1 / (rrf_k + rank)
        by_key[_key(p)] = p
    for rank, p in enumerate(visual, start=1):
        key = _key(p)
        scores[key] = scores.get(key, 0.0) + settings.image_weight / (rrf_k + rank)
        if key in by_key:
            by_key[key].modality = "text+image"
        else:
            by_key[key] = p
    ordered = sorted(scores, key=scores.get, reverse=True)[:k]
    out = []
    for i, key in enumerate(ordered, start=1):
        p = by_key[key]
        p.sid = f"S{i}"
        out.append(p)
    return out

def corroborated(text: list[Passage], visual: list[Passage]) -> list[Passage]:
    """Ne garde un résultat image que si son document figure aussi dans les résultats texte.

    Un résultat visuel isolé (par exemple la figure d'un compresseur pour une question sur une pompe) n'est
    qu'un bruit pour le LLM : CLIP ne distingue pas les modèles d'un même panneau (voir run_image_eval.py).
    """
    docs = {p.payload["document_id"] for p in text}
    return [p for p in visual if p.payload["document_id"] in docs]
