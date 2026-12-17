"""Génère un corpus synthétique (PDF), le manifest.yaml et les questions annotées.

    python scripts/generate_corpus.py [--per-family 18] [--out data/corpus]

Pièges volontaires : les voyants ont la même couleur dans les deux familles mais
une signification différente ; chaque modèle a des valeurs uniques ; des rapports
internes sont réservés au groupe "responsables" ; certaines pages sont scannées
(image sans couche texte) ; un tableau et une figure légendée par manuel.
"""
import argparse
import json
import random
from pathlib import Path

import pymupdf
import yaml

FAMILIES = {
    "pompe": dict(
        prefix="P", base=100, label="pompe centrifuge",
        orange=("Temperature moteur elevee", "seuil", "°C", (70, 95),
                "Reduire le debit et verifier le circuit de refroidissement avant redemarrage."),
        rouge=("Defaut d'etancheite", "fuite maximale", "mL/min", (5, 40),
               "Arreter la pompe, consigner l'equipement et remplacer la garniture mecanique."),
    ),
    "compresseur": dict(
        prefix="C", base=200, label="compresseur a vis",
        orange=("Pression d'huile basse", "seuil", "bar", (12, 25),
                "Controler le niveau d'huile et l'etat du filtre avant toute remise en service."),
        rouge=("Surchauffe de l'etage de compression", "seuil", "°C", (100, 125),
               "Arreter le compresseur, laisser refroidir et inspecter le refroidisseur."),
    ),
}
SEUILS_SECURITE = "Toute intervention exige la consignation de l'equipement par un technicien habilite."


def paragraph(page, y, text, h=70, size=11):
    rc = page.insert_textbox(pymupdf.Rect(50, y, 545, y + h), text, fontsize=size, fontname="helv")
    assert rc >= 0, f"texte trop long : {text[:40]}"
    return y + h


def draw_table(page, y, rows, widths=(50, 125, 125, 195), row_h=60):
    for r, row in enumerate(rows):
        x = 50
        for w, cell in zip(widths, row):
            rect = pymupdf.Rect(x, y, x + w, y + row_h)
            page.draw_rect(rect, width=0.8)
            rc = page.insert_textbox(rect + (3, 3, -3, -3), cell, fontsize=8.5,
                                     fontname="hebo" if r == 0 else "helv")
            assert rc >= 0, f"cellule trop longue : {cell}"
            x += w
        y += row_h
    return y


def panel_pixmap(model):
    tmp = pymupdf.open()
    p = tmp.new_page(width=400, height=180)
    p.draw_rect(pymupdf.Rect(10, 10, 390, 170), color=(0.2, 0.2, 0.2), fill=(0.9, 0.9, 0.9), width=2)
    for i, (name, col) in enumerate([("vert", (0, 0.6, 0)), ("orange", (1, 0.55, 0)),
                                     ("rouge", (0.85, 0, 0)), ("bleu", (0, 0.3, 0.9))]):
        cx = 60 + i * 95
        p.draw_circle((cx, 90), 26, color=(0, 0, 0), fill=col)
        p.insert_text((cx - 20, 150), name, fontsize=11)
    p.insert_text((20, 30), f"Panneau {model}", fontsize=13)
    return p.get_pixmap(dpi=110)


def procedure_text(label, model, hours, oil_h):
    return (f"4. Maintenance preventive de la {label} {model}\n\n"
            f"Le filtre doit etre remplace toutes les {hours} heures de fonctionnement. "
            f"La vidange complete est realisee toutes les {oil_h} heures. "
            f"Apres chaque intervention, verifier les serrages et consigner l'operation. "
            f"{SEUILS_SECURITE}")


def build_manual(path, fam, f, model, rng, scanned):
    orange, rouge = f["orange"], f["rouge"]
    v_or = rng.randint(*orange[3]); v_ro = rng.randint(*rouge[3])
    if orange[2] == "bar":
        v_or = v_or / 10
    kw = rng.randint(5, 90); hours = rng.choice(range(500, 4001, 250)); oil_h = hours * 2
    doc = pymupdf.open()

    p = doc.new_page()
    y = paragraph(p, 50, f"Manuel d'exploitation - {f['label']} {model}", 30, 16)
    paragraph(p, y + 10, (f"Ce document decrit l'exploitation et la maintenance de la {f['label']} {model}. "
                          f"La puissance nominale est de {kw} kW. Il s'adresse aux techniciens de maintenance "
                          f"et ne remplace pas les procedures de securite du site."), 110)

    p = doc.new_page()
    y = paragraph(p, 50, f"2. Voyants du panneau de commande {model}", 30, 13)
    rows = [("Voyant", "Signification", "Seuil", "Action"),
            ("vert", "Fonctionnement normal", "-", "Aucune action."),
            ("orange", orange[0], f"{orange[1]} {v_or} {orange[2]}", orange[4]),
            ("rouge", rouge[0], f"{rouge[1]} {v_ro} {rouge[2]}", rouge[4])]
    draw_table(p, y + 10, rows)

    p = doc.new_page()
    text = procedure_text(f["label"], model, hours, oil_h)
    if scanned:
        tmp = pymupdf.open(); tp = tmp.new_page()
        paragraph(tp, 50, text.split("\n\n")[0], 30, 13)
        paragraph(tp, 100, text.split("\n\n")[1], 200, 13)
        pix = tp.get_pixmap(dpi=200)
        p.insert_image(p.rect, pixmap=pix)          # page sans couche texte
    else:
        y = paragraph(p, 50, text.split("\n\n")[0], 30, 13)
        paragraph(p, y + 10, text.split("\n\n")[1], 200)

    p = doc.new_page()
    y = paragraph(p, 50, "5. Vue du panneau de commande", 30, 13)
    p.insert_image(pymupdf.Rect(80, y + 10, 480, y + 190), pixmap=panel_pixmap(model))
    paragraph(p, y + 200, f"Figure 5.1 - Panneau de commande {model} : voyants vert, orange, rouge et bleu", 40)
    doc.save(path)
    return dict(kw=kw, hours=hours, v_or=v_or, v_ro=v_ro, orange=orange, rouge=rouge)


def build_report(path, f, model, rng):
    cost = rng.randint(12, 90) * 100
    cause = rng.choice(["desalignement de l'accouplement", "usure du roulement avant",
                        "encrassement du refroidisseur", "joint d'arbre defectueux"])
    doc = pymupdf.open(); p = doc.new_page()
    y = paragraph(p, 50, f"Rapport interne d'incident - {f['label']} {model}", 30, 15)
    paragraph(p, y + 10, (f"CONFIDENTIEL - diffusion restreinte aux responsables. L'arret de la {model} a pour cause "
                          f"un {cause}. Le cout de la reparation s'eleve a {cost} EUR."), 150)
    doc.save(path)
    return cause, cost


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-family", type=int, default=18)
    ap.add_argument("--out", type=Path, default=Path("data/corpus"))
    ap.add_argument("--questions", type=Path, default=Path("eval/questions_s1.jsonl"))
    a = ap.parse_args()
    rng = random.Random(42)
    a.out.mkdir(parents=True, exist_ok=True); a.questions.parent.mkdir(parents=True, exist_ok=True)
    manifest, questions = [], []
    all_groups = ["techniciens", "responsables"]
    qid = 0
    image_questions = []
    meaning_questions = []

    def add(q, **kw):
        nonlocal qid; qid += 1
        questions.append(dict(id=f"q{qid:03d}", question=q, **kw))

    for fam, f in FAMILIES.items():
        for i in range(a.per_family):
            model = f"{f['prefix']}-{f['base'] + i + 1}"
            doc_id = f"manuel_{fam}_{model.lower().replace('-', '')}"
            scanned = (i % 6 == 5)
            info = build_manual(a.out / f"{doc_id}.pdf", fam, f, model, rng, scanned)
            manifest.append(dict(file=f"{doc_id}.pdf", document_id=doc_id, version="1.0",
                                 equipment_family=fam, access_groups=all_groups))
            unit = info["orange"][2]
            add(f"Quel est le seuil du voyant orange sur la {f['label']} {model} ?",
                type="doc", user_groups=all_groups, expected_document_id=doc_id, expected_page=2,
                expected_value=str(info["v_or"]))   # tel qu'écrit dans le PDF
            add(f"A quelle frequence remplacer le filtre de la {model} ?",
                type="doc_scanned" if scanned else "doc", user_groups=all_groups,
                expected_document_id=doc_id, expected_page=3, expected_value=str(info["hours"]))
            image_questions.append((doc_id, f"Montre le panneau de commande de la {f['label']} {model}"))
            meaning_questions.append((doc_id, f"Que signifie le voyant orange sur la {f['label']} {model} ?", info["orange"][0]))
            add(f"Quelle est la puissance nominale de la {f['label']} {model} ?",
                type="doc", user_groups=all_groups, expected_document_id=doc_id, expected_page=1,
                expected_value=str(info["kw"]))
        for j in range(2):                                    # rapports internes restreints
            model = f"{f['prefix']}-{f['base'] + j + 1}"
            doc_id = f"rapport_interne_{fam}_{model.lower().replace('-', '')}"
            cause, cost = build_report(a.out / f"{doc_id}.pdf", f, model, rng)
            manifest.append(dict(file=f"{doc_id}.pdf", document_id=doc_id, version="1.0",
                                 equipment_family=fam, access_groups=["responsables"]))
            q = f"Quelle est la cause de l'arret de la {model} et quel est le cout de reparation ?"
            add(q, type="access_allowed", user_groups=["responsables"],
                expected_document_id=doc_id, expected_page=1, expected_value=str(cost))
            add(q, type="access_denied", user_groups=["techniciens"], forbidden_document_id=doc_id)

    for q in ["Quelle est la pression de service du reacteur Z-900 ?",
              "Comment regler le robot de soudure R-77 ?",
              "Quel est le couple de serrage de la turbine T-500 ?",
              "Quelle est la procedure de demarrage de la chaudiere B-12 ?",
              "Quel est le prix d'une pompe P-101 neuve ?"]:
        add(q, type="abstain", user_groups=all_groups)

    for doc_id, q in image_questions:               # ajoutées en fin de liste : les identifiants existants ne bougent pas
        add(q, type="image", user_groups=all_groups, expected_document_id=doc_id,
            expected_page=4, expected_element="figure_4_1")

    for doc_id, q, meaning in meaning_questions:     # « que signifie... » : la réponse est dans la colonne Signification
        add(q, type="doc", user_groups=all_groups, expected_document_id=doc_id, expected_page=2, expected_value=meaning)

    (a.out / "manifest.yaml").write_text(yaml.safe_dump({"documents": manifest}, allow_unicode=True, sort_keys=False),
                                         encoding="utf-8")
    a.questions.write_text("\n".join(json.dumps(q, ensure_ascii=False) for q in questions), encoding="utf-8")
    print(f"{len(manifest)} documents, {len(questions)} questions -> {a.out}, {a.questions}")


if __name__ == "__main__":
    main()
