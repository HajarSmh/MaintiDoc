"""Télécharge à l'avance tous les modèles Hugging Face utilisés : l'API peut ensuite fonctionner sans accès à Internet."""
from maintidoc.config import settings


def main():
    from maintidoc.index import clip_embedder, embedder
    embedder.dim()
    if settings.enable_images:
        clip_embedder.dim()
        clip_embedder.embed_texts(["essai"])
    if settings.reranker_model:
        from maintidoc.rag.reranker import get_reranker
        get_reranker()
    print("Modèles prêts :", settings.embed_model, settings.clip_image_model, settings.clip_text_model,
          settings.reranker_model or "(pas de reranker)")


if __name__ == "__main__":
    main()
