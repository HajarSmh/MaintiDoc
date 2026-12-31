"""Ingestion : manifest -> extraction -> découpage -> embeddings -> Qdrant."""
import argparse
from pathlib import Path

import yaml

from ..schemas import DocumentMeta
from .chunk import chunk_document
from .extract import extract_pdf


def load_manifest(path: Path) -> list[DocumentMeta]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [DocumentMeta(**d) for d in data["documents"]]


def ingest(manifest_path: Path, with_images: bool = True) -> None:
    from ..config import settings
    from ..index import embedder, qdrant_store  # import tardif : les modèles sont lourds

    corpus_dir = manifest_path.parent
    qdrant_store.ensure_collection(embedder.dim())
    if with_images:
        from ..index import clip_embedder
        qdrant_store.ensure_collection(clip_embedder.dim(), settings.image_collection)

    for meta in load_manifest(manifest_path):
        pdf = corpus_dir / meta.file
        if not pdf.exists():
            print(f"[ignoré] fichier absent : {pdf}")
            continue
        elements = chunk_document(meta, extract_pdf(pdf, meta.document_id))
        text_elements = [e for e in elements if e.text]
        image_elements = [e for e in elements if e.image_uri and e.type in ("figure", "page_ocr")]

        qdrant_store.delete_document_everywhere(meta.document_id)   # ré-ingestion propre (texte + images)
        if text_elements:
            qdrant_store.upsert(text_elements, embedder.embed([e.embed_text for e in text_elements]))
        if with_images and image_elements:
            vectors = clip_embedder.embed_images([e.image_uri for e in image_elements])
            qdrant_store.upsert(image_elements, vectors, settings.image_collection)
        print(f"[ok] {meta.document_id} v{meta.version} : {len(text_elements)} éléments texte, "
              f"{len(image_elements) if with_images else 0} images")
    from ..versions import write_index_info
    print("[ok] version de l'index :", write_index_info(manifest_path))
    qdrant_store.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_ing = sub.add_parser("ingest")
    p_ing.add_argument("--manifest", type=Path, default=Path("data/corpus/manifest.yaml"))
    p_ing.add_argument("--no-images", action="store_true", help="ne pas indexer les images (CLIP)")
    p_rm = sub.add_parser("remove", help="retire un corpus de l'index (exemple : corpus_tests)")
    p_rm.add_argument("--manifest", type=Path, required=True)
    p_q = sub.add_parser("search")
    p_q.add_argument("query")
    p_q.add_argument("--groups", nargs="+", required=True)
    p_q.add_argument("--family")
    p_q.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()

    if args.cmd == "ingest":
        ingest(args.manifest, with_images=not args.no_images)
    elif args.cmd == "remove":
        from ..index import qdrant_store
        from ..versions import forget_corpus
        for meta in load_manifest(args.manifest):
            qdrant_store.delete_document_everywhere(meta.document_id)
            print(f"[retiré] {meta.document_id}")
        forget_corpus(args.manifest)
        qdrant_store.close()
    else:
        from ..index import embedder, qdrant_store
        hits = qdrant_store.search(embedder.embed([args.query])[0], args.groups,
                                   args.family, args.limit)
        for h in hits:
            p = h.payload
            print(f"{h.score:.3f}  {p['document_id']} p.{p['page']} [{p['element_id']}]")
            print("   ", (p["text"] or "")[:160].replace("\n", " "))
        qdrant_store.close()


if __name__ == "__main__":
    main()
