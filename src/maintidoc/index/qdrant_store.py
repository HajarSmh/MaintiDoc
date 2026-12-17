import threading

from qdrant_client import QdrantClient, models

from ..config import settings
from ..schemas import Element

_client: QdrantClient | None = None
_client_lock = threading.Lock()


def get_client() -> QdrantClient:
    """Client unique du processus. La création est protégée : en mode local, un 2e client sur le même dossier échoue."""
    global _client
    if _client is None:
        with _client_lock:
            if _client is None:
                try:
                    _client = (QdrantClient(url=settings.qdrant_url) if settings.qdrant_url
                               else QdrantClient(path=settings.qdrant_path))
                except RuntimeError as exc:
                    if "already accessed" not in str(exc):
                        raise
                    raise RuntimeError(
                        "Le dossier Qdrant local est déjà utilisé par un autre processus (autre uvicorn, ingestion ou "
                        "évaluation). Fermez-le puis réessayez, ou utilisez un serveur Qdrant (QDRANT_URL).") from exc
    return _client


def collection_exists(name: str) -> bool:
    return get_client().collection_exists(name)


def ensure_collection(dim: int, collection: str | None = None) -> None:
    name = collection or settings.collection
    client = get_client()
    if not client.collection_exists(name):
        client.create_collection(
            name, vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE))
    if settings.qdrant_url:  # les index de payload n'ont aucun effet en mode local
        for field in ("access_groups", "equipment_family", "document_id", "element_id"):
            client.create_payload_index(name, field, models.PayloadSchemaType.KEYWORD)


def delete_document(document_id: str, collection: str | None = None) -> None:
    """Supprime toutes les versions d'un document d'une collection."""
    get_client().delete(
        collection or settings.collection,
        points_selector=models.FilterSelector(filter=models.Filter(must=[
            models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))])))


def delete_document_everywhere(document_id: str) -> None:
    """Texte ET images : une réindexation ne doit laisser aucun vecteur périmé."""
    for name in (settings.collection, settings.image_collection):
        if collection_exists(name):
            delete_document(document_id, name)


def upsert(elements: list[Element], vectors: list[list[float]], collection: str | None = None) -> None:
    points = [models.PointStruct(id=e.point_id, vector=v, payload=e.model_dump())
              for e, v in zip(elements, vectors)]
    get_client().upsert(collection or settings.collection, points=points)


def acl_filter(user_groups: list[str], family: str | None = None) -> models.Filter:
    """Filtre d'accès appliqué DANS la requête vectorielle (avant récupération)."""
    must = [models.FieldCondition(key="access_groups", match=models.MatchAny(any=user_groups))]
    if family:
        must.append(models.FieldCondition(key="equipment_family",
                                          match=models.MatchValue(value=family)))
    return models.Filter(must=must)


def search(query_vector: list[float], user_groups: list[str], family: str | None = None,
           limit: int = 5, collection: str | None = None):
    return get_client().query_points(
        collection or settings.collection, query=query_vector, limit=limit,
        query_filter=acl_filter(user_groups, family), with_payload=True).points


def get_element(document_id: str, element_id: str, user_groups: list[str]) -> dict | None:
    """Ouvre un élément précis (texte ou image), uniquement s'il est accessible (sinon None)."""
    flt = models.Filter(must=[
        models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id)),
        models.FieldCondition(key="element_id", match=models.MatchValue(value=element_id)),
        models.FieldCondition(key="access_groups", match=models.MatchAny(any=user_groups)),
    ])
    for name in (settings.collection, settings.image_collection):
        if not collection_exists(name):
            continue
        points, _ = get_client().scroll(name, scroll_filter=flt, limit=1, with_payload=True)
        if points:
            return points[0].payload
    return None


def close() -> None:
    global _client
    with _client_lock:
        if _client is not None:
            _client.close()
            _client = None
