"""Données plus difficiles que le premier jeu, qui saturait (100 % avant même l'entraînement).

    python scripts/build_hard_data.py        (API arrêtée : la recherche réelle sert à trouver les négatifs)

1. eval/questions_difficiles.jsonl, sur les 6 manuels de TEST : symptôme sans nom de voyant, question inversée, modèle sans tiret,
   fautes de frappe, demande indirecte ; et questions SANS réponse portant sur des équipements qui, eux, semblent connus
   (information absente, voyant bleu non documenté, modèle inexistant).
2. data/reranker_v2/{train,val,test}.jsonl : les négatifs sont les pages que la recherche classe réellement trop haut.
   Mêmes partitions de manuels que le premier jeu : aucun contenu des manuels de test, même comme négatif.
   Les formulations difficiles de l'évaluation sont absentes de l'entraînement. Le jeu de test est celui du premier jeu.
"""
import argparse
import json
import random
import re
import shutil
from collections import Counter
from pathlib import Path

from build_reranker_dataset import facts, normalized, split_of

from maintidoc.index import qdrant_store
from maintidoc.ingestion.chunk import chunk_document
from maintidoc.ingestion.extract import extract_pdf
from maintidoc.ingestion.pipeline import load_manifest
from maintidoc.rag import retriever
from maintidoc.rag.reranker import candidate_text

GROUPS = ["techniciens"]
# (style, question, type de fait, couleur) ; {m} = P-101, {s} = P101
EVAL = {
    "pompe": [("symptome", "La {m} chauffe anormalement, à partir de combien de degrés faut-il s'inquiéter ?", "seuil", "orange"),
              ("symptome", "Ça goutte sous la {m}, quel débit de fuite est toléré ?", "seuil", "rouge"),
              ("inverse", "Quel voyant de la {m} signale une fuite ?", "couleur", "rouge")],
    "compresseur": [("symptome", "L'huile de {m} manque de pression, quelle est la limite basse ?", "seuil", "orange"),
                    ("symptome", "{m} monte en température, à combien de degrés faut-il l'arrêter ?", "seuil", "rouge"),
                    ("inverse", "Quel voyant de {m} signale un manque de pression d'huile ?", "couleur", "orange")],
    "commun": [("sans_tiret", "seuil orange {s}", "seuil", "orange"),
               ("sans_tiret", "puissance {s}", "puissance", None),
               ("fautes", "cest koi le seuil du voyan rouge sur la {m}", "seuil", "rouge"),
               ("fautes", "kan changer le filtre {m}", "filtre", None),
               ("indirecte", "Mon collègue a vu une lumière orange sur {m} en prenant son poste : quelle valeur a été franchie ?",
                "seuil", "orange"),
               ("indirecte", "La dernière vidange de {m} remonte à longtemps, quel intervalle ne faut-il pas dépasser ?",
                "vidange", None),
               ("indirecte", "Le voyant vert de {m} est allumé, la situation est-elle normale ?", "vert", None)],
}
NO_ANSWER = ([("information_absente", q.format(m=m)) for m in ("P-101", "P-118", "C-209") for q in (
                "Quel est le poids de {m} ?", "Quel est le couple de serrage des boulons de {m} ?",
                "Quelle est la tension d'alimentation de {m} ?", "Quel est le niveau sonore de {m} ?")]
             + [("voyant_non_documente", f"Que signifie le voyant bleu sur {m} ?") for m in ("P-101", "P-109", "C-201", "C-218")]
             + [("modele_inexistant", q) for q in (
                "Quel est le seuil du voyant orange sur la pompe P-125 ?", "Quelle est la puissance nominale de la pompe P-140 ?",
                "A quelle fréquence remplacer le filtre de la P-125 ?", "Que signifie le voyant rouge sur la pompe P-140 ?",
                "Quel est le seuil du voyant rouge sur le compresseur C-230 ?", "Quelle est la puissance nominale de C-250 ?",
                "A quelle fréquence remplacer le filtre de C-230 ?", "Que signifie le voyant orange sur C-250 ?")])
# Jeu de CONFIRMATION : autres manuels (partition de validation) et autres tournures, écrit avant de mesurer la règle
# « équipement nommé » de rag/chain.py, dont les réglages ont été choisis avec le jeu ci-dessus.
CONFIRM = {
    "pompe": [("symptome", "La garniture de {m} suinte, quelle fuite reste admissible ?", "seuil", "rouge"),
              ("symptome", "Moteur brûlant au toucher sur {m}, quelle température ne pas dépasser ?", "seuil", "orange")],
    "compresseur": [("symptome", "La pression d'huile baisse sur {m}, quel est le minimum ?", "seuil", "orange"),
                    ("symptome", "{m} est en surchauffe, quelle température déclenche l'alarme ?", "seuil", "rouge")],
    "commun": [("sans_tiret", "{s} filtre heures", "filtre", None), ("sans_tiret", "vidange {s}", "vidange", None),
               ("fautes", "c quoi la puissanse de {m}", "puissance", None),
               ("fautes", "a combien salume le voyan rouge {m}", "seuil", "rouge"),
               ("indirecte", "Avant de partir en week-end, je veux savoir quand vidanger {m}.", "vidange", None),
               ("indirecte", "Un témoin rouge s'est déclenché sur {m} cette nuit : quelle limite a été dépassée ?", "seuil", "rouge"),
               ("indirecte", "Je dois choisir un câble pour {m}, combien de kilowatts consomme-t-elle ?", "puissance", None)],
}
CONFIRM_ABSENT = ("Qui est le fabricant de {m} ?", "Quelle est la vitesse de rotation de {m} ?", "Quelles sont les dimensions de {m} ?",
                  "Combien de litres d'huile contient {m} ?")
CONFIRM_UNKNOWN = ("Quel est le seuil du voyant rouge sur la pompe P-132 ?", "puissance P145", "Quand vidanger la P-119 ?",
                   "Que signifie le voyant orange sur C-219 ?", "filtre C240", "Quel est le seuil du voyant orange de C-260 ?")
TRAIN = {
    "pompe": [("Le moteur de {m} est trop chaud, quelle est la température limite ?", "seuil", "orange"),
              ("{m} perd de l'eau, quelle fuite maximale est acceptée ?", "seuil", "rouge")],
    "compresseur": [("Pression d'huile faible sur {m}, quel est le seuil ?", "seuil", "orange"),
                    ("{m} surchauffe, à quelle température intervenir ?", "seuil", "rouge")],
    "commun": [("{s} voyant orange ?", "signification", "orange"), ("{s} combien de kW", "puissance", None),
               ("Un témoin rouge clignote sur {m}, est-ce grave ?", "signification", "rouge"),
               ("filtre {s} nombre d'heures", "filtre", None), ("Montre-moi le dessin du panneau de {m}", "panneau", None)],
}


def find(found: list[dict], kind: str, color: str | None) -> dict | None:
    """Fait correspondant, avec la valeur que la réponse doit contenir."""
    if kind in ("couleur", "vert"):
        table = next(f for f in found if f["kind"] == "seuil")
        return table | dict(value=color or "normal")
    return next((f for f in found if f["kind"] == kind and f.get("color") == color), None)


def mined(question: str, document_id: str, page: int, value: str, allowed: set[str]) -> list[dict]:
    """Pages fausses les mieux classées par la recherche, parmi les manuels de la même partition."""
    out = []
    for p in retriever.retrieve(question, GROUPS, k=20):
        d = p.payload
        if d["document_id"] not in allowed or (d["document_id"], d["page"]) == (document_id, page):
            continue
        if d["document_id"] == document_id and value in candidate_text(d):
            continue                                            # cette autre page répond aussi : pas un négatif
        out.append(d)
    return out


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=Path("data/corpus/manifest.yaml"))
    ap.add_argument("--first", type=Path, default=Path("data/reranker"))
    ap.add_argument("--out", type=Path, default=Path("data/reranker_v2"))
    ap.add_argument("--questions", type=Path, default=Path("eval/questions_difficiles.jsonl"))
    ap.add_argument("--figures", type=Path, default=Path("data/figures"))
    ap.add_argument("--keep", type=int, default=360, help="questions reprises du premier jeu d'entraînement")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--confirmation", type=Path, help="écrit seulement le jeu de confirmation dans ce fichier")
    a = ap.parse_args()
    templates, target = (CONFIRM, "val") if a.confirmation else (EVAL, "test")
    rng, rank = random.Random(42), Counter()
    hard, fresh, members = [], [], {"train": set(), "val": set(), "test": set()}
    for meta in load_manifest(a.manifest):
        if not meta.document_id.startswith("manuel_") or "techniciens" not in meta.access_groups:
            continue
        family, split = meta.equipment_family, split_of(rank[meta.equipment_family])
        rank[family] += 1
        members[split].add(meta.document_id)
        if split == "val" and not a.confirmation or a.confirmation and split != "val":
            continue
        elements = chunk_document(meta, extract_pdf(a.manifest.parent / meta.file, meta.document_id, a.figures))
        found, model = facts(elements), re.search(r"[PC]-\d{3}", elements[0].doc_title)[0]
        names = dict(m=model, s=model.replace("-", ""))
        if split == target:
            for style, text, kind, color in templates[family] + templates["commun"]:
                fact = find(found, kind, color)
                if fact:
                    number = re.search(r"\d+(?:\.\d+)?", fact["value"])
                    hard.append(dict(question=text.format(**names), type="doc", style=style, user_groups=GROUPS,
                                     expected_document_id=meta.document_id, expected_page=fact["pos"].page,
                                     expected_value=number[0] if number and kind != "puissance" else fact["value"]))
        else:
            for text, kind, color in TRAIN[family] + TRAIN["commun"]:
                fact = find(found, kind, color)
                if fact:
                    fresh.append(dict(question=text.format(**names), kind=kind, expected_value=fact["value"],
                                      document_id=meta.document_id, page=fact["pos"].page, element_id=fact["pos"].element_id,
                                      positive=candidate_text(fact["pos"].model_dump())))
    if a.confirmation:
        models = sorted({re.search(r"[PC]-\d{3}", q["question"])[0] for q in hard if re.search(r"[PC]-\d{3}", q["question"])})
        absent = [("information_absente", q.format(m=m)) for m in models[::2] for q in CONFIRM_ABSENT]
        absent += [("voyant_non_documente", f"Que signifie le voyant blanc sur {m} ?") for m in models[:4]]
        absent += [("modele_inexistant", q) for q in CONFIRM_UNKNOWN]
        hard += [dict(question=q, type="abstain", style=style, user_groups=GROUPS) for style, q in absent]
        write(a.confirmation, [dict(id=f"v{i:03d}", **q) for i, q in enumerate(hard, 1)])
        print(len(hard), "questions de confirmation :", dict(Counter(q["style"] for q in hard)))
        return
    hard += [dict(question=q, type="abstain", style=style, user_groups=GROUPS) for style, q in NO_ANSWER]
    write(a.questions, [dict(id=f"d{i:03d}", **q) for i, q in enumerate(hard, 1)])
    print(len(hard), "questions difficiles :", dict(Counter(q["style"] for q in hard)))
    if a.eval_only:
        return

    read = lambda n: [json.loads(x) for x in (a.first / f"{n}.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]  # noqa: E731
    known = {normalized(q["question"]) for q in hard}
    stats = {}
    for split, source in (("train", rng.sample(read("train"), a.keep) + fresh), ("val", read("val"))):
        rows = []
        for r in source:
            assert normalized(r["question"]) not in known, r["question"]
            wrong = mined(r["question"], r["document_id"], r["page"], r["expected_value"], members[split])
            for d in wrong[:2 if split == "train" and r in fresh else 1]:
                same = d["document_id"] == r["document_id"]
                rows.append({k: r[k] for k in ("question", "kind", "expected_value", "document_id", "page", "element_id",
                                               "positive")} | dict(negative_kind="recherche_meme_manuel" if same
                                                                   else "recherche_autre_manuel", negative=candidate_text(d)))
        write(a.out / f"{split}.jsonl", rows)
        stats[split] = dict(n=len(rows), negatives=Counter(r["negative_kind"] for r in rows), kinds=Counter(r["kind"] for r in rows))
    shutil.copyfile(a.first / "test.jsonl", a.out / "test.jsonl")
    (a.out / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False))
    qdrant_store.close()


if __name__ == "__main__":
    main()
