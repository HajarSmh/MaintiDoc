"""Versions associées à chaque réponse : modèle, prompt, reranker, index. Permettent de comparer et de revenir en arrière."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from .config import settings


def _read() -> dict:
    path = Path(settings.index_info)
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _write(info: dict) -> None:
    path = Path(settings.index_info)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")


def index_version() -> str:
    corpora = _read().get("corpora", {})
    if not corpora:
        return "inconnue (réindexer pour l'enregistrer)"
    joined = json.dumps({k: v["version"] for k, v in corpora.items()}, sort_keys=True)
    return hashlib.sha256(joined.encode()).hexdigest()[:12]


def write_index_info(manifest: Path) -> str:
    """Empreinte des PDF, du manifest et des réglages d'indexation, écrite à la fin d'une ingestion."""
    digest = hashlib.sha256()
    for f in [manifest, *sorted(manifest.parent.glob("*.pdf"))]:
        digest.update(f.name.encode())
        digest.update(f.read_bytes())
    digest.update(json.dumps([settings.embed_model, settings.clip_image_model, settings.chunk_max_chars]).encode())
    info = _read()
    info.setdefault("corpora", {})[manifest.parent.name] = {
        "version": digest.hexdigest()[:12], "embed_model": settings.embed_model,
        "ingested_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    _write(info)
    return index_version()


def forget_corpus(manifest: Path) -> None:
    info = _read()
    if info.get("corpora", {}).pop(manifest.parent.name, None):
        _write(info)
