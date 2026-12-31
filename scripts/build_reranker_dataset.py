"""Construit le jeu d'entraînement du reranker : question, passage pertinent, passage négatif difficile.

    python scripts/build_reranker_dataset.py          -> data/reranker/{train,val,test}.jsonl + stats.json

- Les passages sont ceux de l'ingestion (extraction et découpage réels, OCR compris), pas du texte recopié.
- Séparation par DOCUMENT (24 / 6 / 6 manuels) ET par formulation : la validation et le test emploient des tournures
  absentes de l'entraînement. Aucune question de eval/questions_s1.jsonl n'y figure.
- Trois familles de négatifs : autre page du même manuel, même page d'un autre modèle, même voyant de l'autre famille.
- Les rapports internes (accès restreint) sont exclus : un modèle ne doit pas être entraîné sur du contenu réservé.
- Vérification automatique : le passage pertinent contient la valeur attendue, le négatif ne répond pas à la question.
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

from maintidoc.ingestion.chunk import chunk_document
from maintidoc.ingestion.extract import extract_pdf
from maintidoc.ingestion.pipeline import load_manifest
from maintidoc.rag.reranker import candidate_text

# type de fait -> (formulations d'entraînement, formulations réservées à la validation et au test)
PHRASINGS = {
    "signification": (["Le voyant {c} de la {m} est allumé, qu'est-ce que cela veut dire ?",
                       "À quoi correspond le témoin {c} sur {m} ?",
                       "{m} : cause indiquée par le voyant {c}"],
                      ["Comment interpréter l'allumage du voyant {c} de l'équipement {m} ?",
                       "Le témoin {c} vient de s'allumer sur {m}, quel est le problème signalé ?"]),
    "seuil": (["À partir de quelle valeur le voyant {c} de la {m} se déclenche-t-il ?",
               "Valeur limite associée au témoin {c}, {m}",
               "Quelle limite déclenche l'alerte {c} de {m} ?"],
              ["Sur {m}, quand le voyant {c} s'allume-t-il exactement ?",
               "Donne-moi le seuil d'alarme {c} pour {m}."]),
    "action": (["Que faire quand le voyant {c} de la {m} s'allume ?",
                "Conduite à tenir : témoin {c} sur {m}",
                "Voyant {c} allumé sur {m}, quelle intervention est prévue ?"],
               ["Quelle procédure suivre si {m} affiche le voyant {c} ?",
                "Quelles vérifications faire après une alarme {c} sur {m} ?"]),
    "filtre": (["Tous les combien changer le filtre de {m} ?",
                "Périodicité de remplacement du filtre, {m}",
                "Après combien d'heures le filtre de la {m} doit-il être changé ?"],
               ["Quelle est la durée de vie du filtre sur {m} ?",
                "Le filtre de {m} se remplace au bout de combien de temps ?"]),
    "vidange": (["Quand faire la vidange complète de {m} ?",
                 "Intervalle de vidange de la {m}",
                 "Combien d'heures entre deux vidanges sur {m} ?"],
                ["À quel moment vidanger {m} ?", "Quelle est la fréquence de vidange pour {m} ?"]),
    "puissance": (["Combien de kW développe {m} ?", "Puissance de la {m}", "Quelle est la puissance indiquée pour {m} ?"],
                  ["{m} fait combien de kilowatts ?", "Je cherche la puissance nominale de l'équipement {m}."]),
    "panneau": (["Où voir le schéma du panneau de {m} ?", "Illustration du panneau de commande, {m}",
                 "À quoi ressemble le panneau de la {m} ?"],
                ["Affiche la figure du panneau de {m}.", "Existe-t-il une vue du tableau de commande de {m} ?"]),
}


def split_of(rank: int) -> str:
    """Par famille, sur 18 manuels : 12 entraînement, 3 validation, 3 test.

    Les manuels scannés (rangs 5, 11 et 17) sont répartis entre les trois parties. P-101, dont la recherche échoue sur
    « Que signifie le voyant orange », est dans le test : l'entraînement ne le voit jamais.
    """
    return "test" if rank in (0, 8, 17) else "val" if rank in (3, 11, 14) else "train"


def table_rows(markdown: str) -> dict[str, list[str]]:
    rows = [[c.strip().replace("<br>", " ") for c in line.strip().strip("|").split("|")]
            for line in markdown.splitlines() if line.strip().startswith("|")]
    return {r[0].strip("*"): r for r in rows if len(r) == 4}


def facts(elements: list) -> list[dict]:
    """Faits lus dans les passages extraits : type, voyant, valeur attendue, passage."""
    by_page = lambda n, *types: next(e for e in elements if e.page == n and e.type in types)   # noqa: E731
    table, upkeep = by_page(2, "table"), by_page(3, "paragraph", "page_ocr")
    intro, figure = by_page(1, "paragraph"), by_page(4, "figure")
    out = []
    rows = table_rows(table.text)
    for color in ("orange", "rouge"):
        _, meaning, threshold, action = rows[color]
        out += [dict(kind="signification", color=color, value=meaning, pos=table),
                dict(kind="seuil", color=color, value=threshold, pos=table),
                dict(kind="action", color=color, value=action, pos=table)]
    hours = re.search(r"toutes les\s+(\d+)\s+heures.*?toutes les\s+(\d+)\s+heures", upkeep.text, re.S)
    if hours:                       # une page scannée mal lue par l'OCR est écartée, et comptée dans stats.json
        out += [dict(kind="filtre", value=hours[1], pos=upkeep), dict(kind="vidange", value=hours[2], pos=upkeep)]
    out += [dict(kind="puissance", value=re.search(r"(\d+) kW", intro.text)[1] + " kW", pos=intro),
            dict(kind="panneau", value="Panneau de commande", pos=figure)]
    return out


def negatives(fact: dict, own: list, sibling: list, other_family: list) -> list[tuple[str, object]]:
    pos = fact["pos"]
    same_doc = [e for e in own if e.page != pos.page and fact["value"] not in candidate_text(e.model_dump())]
    # La légende de la figure cite les mêmes voyants que le tableau : c'est l'erreur observée en évaluation.
    same_doc.sort(key=lambda e: (e.type != "figure", e.page))
    twin = lambda els: next(e for e in els if e.page == pos.page and e.type in   # noqa: E731
                            ((pos.type,) if pos.type in ("table", "figure") else ("paragraph", "page_ocr")))
    return [("autre_page", same_doc[0]), ("autre_modele", twin(sibling)), ("autre_famille", twin(other_family))]


def normalized(q: str) -> str:
    return re.sub(r"\W+", " ", q.lower()).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=Path("data/corpus/manifest.yaml"))
    ap.add_argument("--questions", type=Path, default=Path("eval/questions_s1.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("data/reranker"))
    ap.add_argument("--figures", type=Path, default=Path("data/figures"))
    a = ap.parse_args()

    manuals = {"pompe": [], "compresseur": []}
    for meta in load_manifest(a.manifest):
        if "techniciens" in meta.access_groups and meta.document_id.startswith("manuel_"):
            manuals[meta.equipment_family].append(
                (meta, chunk_document(meta, extract_pdf(a.manifest.parent / meta.file, meta.document_id, a.figures))))

    benchmark = {normalized(json.loads(line)["question"])
                 for line in a.questions.read_text(encoding="utf-8").splitlines() if line.strip()}
    splits, docs, skipped = {"train": [], "val": [], "test": []}, {"train": [], "val": [], "test": []}, 0
    for family, items in manuals.items():
        others = manuals["compresseur" if family == "pompe" else "pompe"]
        members = {s: [i for i in range(len(items)) if split_of(i) == s] for s in splits}
        for i, (meta, elements) in enumerate(items):
            split = split_of(i)
            docs[split].append(meta.document_id)
            peers = members[split]                    # les négatifs restent dans la même partition : pas de fuite
            sibling = items[peers[(peers.index(i) + 1) % len(peers)]][1]
            model = re.search(r"[PC]-\d{3}", elements[0].doc_title)[0]
            found = facts(elements)
            skipped += 10 - len(found)
            for f_index, fact in enumerate(found):
                hard = negatives(fact, elements, sibling, others[i][1])
                for q_index, template in enumerate(PHRASINGS[fact["kind"]][0 if split == "train" else 1]):
                    question = template.format(m=model, c=fact.get("color", ""))
                    neg_kind, neg = hard[(i + f_index + q_index) % len(hard)]
                    positive, negative = candidate_text(fact["pos"].model_dump()), candidate_text(neg.model_dump())
                    assert fact["value"] in positive, (question, fact["value"])
                    assert (neg.document_id, neg.page) != (fact["pos"].document_id, fact["pos"].page)
                    assert neg.document_id != meta.document_id or fact["value"] not in negative
                    assert normalized(question) not in benchmark, question
                    splits[split].append(dict(
                        question=question, kind=fact["kind"], negative_kind=neg_kind, expected_value=fact["value"],
                        document_id=meta.document_id, page=fact["pos"].page, element_id=fact["pos"].element_id,
                        positive=positive, negative=negative))

    a.out.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        (a.out / f"{name}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                                             encoding="utf-8")
    seen = {n: {normalized(r["question"]) for r in rows} for n, rows in splits.items()}
    assert not seen["train"] & (seen["val"] | seen["test"]) and not seen["val"] & seen["test"]
    stats = dict(total=sum(map(len, splits.values())), skipped_facts=skipped, documents=docs, **{
        n: dict(n=len(r), kinds=Counter(x["kind"] for x in r), negatives=Counter(x["negative_kind"] for x in r))
        for n, r in splits.items()})
    (a.out / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print({n: len(r) for n, r in splits.items()}, "total", stats["total"], "| faits écartés (OCR) :", skipped)


if __name__ == "__main__":
    main()
