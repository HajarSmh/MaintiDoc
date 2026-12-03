"""Évaluation de la recherche visuelle (CLIP) : texte->image, image->image, et fusion texte+image.

    python eval/run_image_eval.py [--questions eval/questions_s1.jsonl]

Attention : les 36 panneaux du corpus synthétique ont la même mise en page et ne diffèrent que par le
numéro de modèle écrit dessus. Un score modeste en recherche image seule est donc attendu ; la fusion
avec la légende textuelle est justement là pour lever cette ambiguïté.
"""
import argparse
import io
import json
from pathlib import Path

from PIL import Image

from maintidoc.config import settings
from maintidoc.index import clip_embedder, qdrant_store
from maintidoc.rag import retriever

GROUPS = ["techniciens", "responsables"]


def rate(ranks: list[int | None], k: int) -> float:
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks) if ranks else float("nan")


def rank_of(keys: list[tuple[str, str]], target: tuple[str, str]) -> int | None:
    return keys.index(target) + 1 if target in keys else None


def perturb(path: str) -> bytes:
    """Simule une photo : réduction, recadrage léger, compression JPEG forte."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        im = im.crop((int(w * .03), int(h * .03), int(w * .97), int(h * .97)))
        im = im.resize((int(im.width * .7), int(im.height * .7)))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=40)
        return buf.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", type=Path, default=Path("eval/questions_s1.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("eval/results_images.json"))
    a = ap.parse_args()
    questions = [json.loads(l) for l in a.questions.read_text(encoding="utf-8").splitlines()
                 if l.strip() and json.loads(l)["type"] == "image"]
    name = settings.image_collection

    # --- A. texte -> image (CLIP seul), B. texte seul (BGE-M3), C. fusion RRF ---
    ranks = {"image_seule": [], "texte_seul": [], "fusion": []}
    figure_share, family_hits = [], []
    for q in questions:
        target = (q["expected_document_id"], q["expected_element"])
        hits = qdrant_store.search(clip_embedder.embed_texts([q["question"]])[0], q["user_groups"],
                                   limit=10, collection=name)
        keys = [(h.payload["document_id"], h.payload["element_id"]) for h in hits]
        ranks["image_seule"].append(rank_of(keys, target))
        figure_share.append(sum(h.payload["type"] == "figure" for h in hits[:5]) / max(1, len(hits[:5])))
        family = q["expected_document_id"].split("_")[1]
        family_hits.append(any(h.payload["equipment_family"] == family for h in hits[:5]))

        text = retriever.retrieve(q["question"], q["user_groups"], k=10)
        ranks["texte_seul"].append(rank_of([(p.payload["document_id"], p.payload["element_id"]) for p in text], target))
        visual = retriever.retrieve_visual(q["question"], q["user_groups"], k=10)
        fused = retriever.fuse(text, visual, k=10)
        ranks["fusion"].append(rank_of([(p.payload["document_id"], p.payload["element_id"]) for p in fused], target))

    print(f"Texte -> image : {len(questions)} questions (figure attendue = figure_4_1 du bon manuel)")
    for mode, rs in ranks.items():
        print(f"  {mode:12} Recall@1={rate(rs, 1):.2f}  Recall@5={rate(rs, 5):.2f}  Recall@10={rate(rs, 10):.2f}")
    print(f"  image seule : part de figures dans le top 5 = {sum(figure_share) / len(figure_share):.2f} ; "
          f"bonne famille dans le top 5 = {sum(family_hits) / len(family_hits):.2f}")

    # --- D. image -> image avec photo simulée (perturbée) ---
    points, _ = qdrant_store.get_client().scroll(name, limit=2000, with_payload=True)
    figures = [p.payload for p in points if p.payload["type"] == "figure"]
    i2i = []
    for payload in figures:
        hits = qdrant_store.search(clip_embedder.embed_image_bytes(perturb(payload["image_uri"])), GROUPS,
                                   limit=10, collection=name)
        keys = [(h.payload["document_id"], h.payload["element_id"]) for h in hits]
        i2i.append(rank_of(keys, (payload["document_id"], payload["element_id"])))
    print(f"\nImage -> image (photo simulée), {len(figures)} figures")
    print(f"  Recall@1={rate(i2i, 1):.2f}  Recall@5={rate(i2i, 5):.2f}  Recall@10={rate(i2i, 10):.2f}")

    a.out.write_text(json.dumps(dict(
        text_to_image={m: dict(recall_at_1=rate(r, 1), recall_at_5=rate(r, 5), recall_at_10=rate(r, 10))
                       for m, r in ranks.items()},
        image_to_image=dict(n=len(figures), recall_at_1=rate(i2i, 1), recall_at_5=rate(i2i, 5))), indent=2))
    qdrant_store.close()


if __name__ == "__main__":
    main()
