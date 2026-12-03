from functools import lru_cache

from ..config import settings


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(settings.embed_model, device="cpu")


def dim() -> int:
    m = _model()
    fn = getattr(m, "get_embedding_dimension", None) or m.get_sentence_embedding_dimension
    return fn()


def embed(texts: list[str], batch_size: int = 8) -> list[list[float]]:
    # BGE-M3 n'exige pas de préfixe de requête ; vecteurs normalisés pour la similarité cosinus.
    return _model().encode(texts, batch_size=batch_size, normalize_embeddings=True,
                           show_progress_bar=len(texts) > 16).tolist()