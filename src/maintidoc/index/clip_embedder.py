"""Embeddings image/texte CLIP (même espace vectoriel) : photos et schémas <-> questions en français.

- images : clip-ViT-B-32
- textes : clip-ViT-B-32-multilingual-v1 (aligné sur l'espace des images de clip-ViT-B-32)
"""
import io
from functools import lru_cache

from PIL import Image, UnidentifiedImageError

from ..config import settings


@lru_cache(maxsize=1)
def _text_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(settings.clip_text_model, device="cpu")


@lru_cache(maxsize=1)
def _image_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(settings.clip_image_model, device="cpu")


def dim() -> int:
    m = _image_model()
    fn = getattr(m, "get_embedding_dimension", None) or m.get_sentence_embedding_dimension
    return fn()


def load_image(data: bytes) -> Image.Image:
    """Décode une image envoyée par un utilisateur, avec une limite de taille en pixels."""
    try:
        img = Image.open(io.BytesIO(data))
        if img.width * img.height > settings.max_image_pixels:
            raise ValueError("Image trop grande.")
        return img.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Image illisible.") from exc


def _encode_images(images: list[Image.Image]) -> list[list[float]]:
    return _image_model().encode(images, batch_size=8, normalize_embeddings=True).tolist()


def embed_texts(texts: list[str]) -> list[list[float]]:
    return _text_model().encode(texts, batch_size=16, normalize_embeddings=True).tolist()


def embed_images(paths: list[str]) -> list[list[float]]:
    images = []
    for path in paths:
        with Image.open(path) as img:
            images.append(img.convert("RGB"))
    return _encode_images(images)


def embed_image_bytes(data: bytes) -> list[float]:
    return _encode_images([load_image(data)])[0]