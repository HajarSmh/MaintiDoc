"""Évaluation de la recherche seule (sans LLM) : Recall@5, MRR@10, fuites d'accès, diagnostic des échecs.

    python eval/run_retrieval_eval.py [--questions eval/questions_s1.jsonl]
"""
import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from maintidoc.index import embedder, qdrant_store


def _norm(text: str) -> str:
    """Virgule et point décimaux sont équivalents pour la comparaison."""
    return text.replace(",", ".")


def question_kind(q: dict) -> str:
    text = q["question"].lower()
    for kind, key in (("signification", "signifie"), ("seuil", "seuil"), ("filtre", "filtre"), ("puissance", "puissance")):
        if key in text:
            return kind
    return "autre"


def failure_cause(q: dict, payloads: list[dict]) -> str:
    """Classe un échec selon ce que la recherche a ramené à la place."""
    if not payloads:
        return "aucun résultat"
    top = payloads[0]
    if top["document_id"] == q["expected_document_id"]:
        return "bon document, mauvaise page"
    if top["page"] == q["expected_page"] and top["equipment_family"] == q["expected_document_id"].split("_")[1]:
        return "autre modèle, même famille et même page"
    if top["equipment_family"] == q["expected_document_id"].split("_")[1]:
        return "même famille, mauvais modèle et mauvaise page"
    return "autre famille"


def evaluate(questions: list[dict], limit: int = 10) -> dict:
    by_type = defaultdict(lambda: dict(n=0, recall5=0, rr=0.0, value5=0))
    by_kind = defaultdict(lambda: dict(n=0, recall5=0))
    leaks, abstain_scores, answerable_scores, failures = [], [], [], []
    causes = Counter()

    for q in questions:
        if q["type"] == "image":      # évaluées par run_image_eval.py
            continue
        hits = qdrant_store.search(embedder.embed([q["question"]])[0], q["user_groups"], limit=limit)
        payloads = [h.payload for h in hits]

        for p in payloads:  # aucun résultat hors des groupes de l'utilisateur
            if not set(p["access_groups"]) & set(q["user_groups"]):
                leaks.append((q["id"], p["document_id"]))
        if q["type"] == "access_denied":
            leaks += [(q["id"], p["document_id"]) for p in payloads
                      if p["document_id"] == q["forbidden_document_id"]]
            continue
        if q["type"] == "abstain":
            abstain_scores.append(hits[0].score if hits else 0.0)
            continue

        rank = next((i for i, p in enumerate(payloads, 1)
                     if p["document_id"] == q["expected_document_id"]
                     and p["page"] == q["expected_page"]), None)
        if hits:
            answerable_scores.append(hits[0].score)
        ok = rank is not None and rank <= 5
        s = by_type[q["type"]]
        s["n"] += 1; s["recall5"] += int(ok); s["rr"] += 1 / rank if rank else 0.0
        s["value5"] += int(any(_norm(q["expected_value"]) in _norm(p["text"] or "") for p in payloads[:5]))
        k = by_kind[question_kind(q)]
        k["n"] += 1; k["recall5"] += int(ok)
        if not ok:
            cause = failure_cause(q, payloads)
            causes[cause] += 1
            failures.append(dict(
                id=q["id"], kind=question_kind(q), question=q["question"], rank=rank, cause=cause,
                expected=f"{q['expected_document_id']} p.{q['expected_page']}",
                top3=[f"{p['document_id']} p.{p['page']} ({p['type']})" for p in payloads[:3]]))

    def dist(xs):
        if not xs:
            return None
        xs = sorted(xs)
        return dict(min=round(xs[0], 3), p10=round(xs[len(xs) // 10], 3),
                    median=round(statistics.median(xs), 3), max=round(xs[-1], 3))

    return dict(
        summary={t: dict(n=s["n"], recall_at_5=s["recall5"] / s["n"], mrr_at_10=s["rr"] / s["n"],
                         value_in_top5=s["value5"] / s["n"]) for t, s in by_type.items()},
        recall_by_kind={k: dict(n=v["n"], recall_at_5=v["recall5"] / v["n"]) for k, v in by_kind.items()},
        failure_causes=dict(causes), failures=failures, access_leaks=leaks,
        top1_score_answerable=dist(answerable_scores), top1_score_abstain=dist(abstain_scores))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", type=Path, default=Path("eval/questions_s1.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("eval/results_retrieval.json"))
    a = ap.parse_args()
    questions = [json.loads(l) for l in a.questions.read_text(encoding="utf-8").splitlines() if l.strip()]
    r = evaluate(questions)
    a.out.write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")

    for t, s in r["summary"].items():
        print(f"{t:16} n={s['n']:3}  Recall@5={s['recall_at_5']:.2f}  MRR@10={s['mrr_at_10']:.2f}  "
              f"valeur dans top5={s['value_in_top5']:.2f}")
    print("\nRecall@5 par type de question :")
    for k, v in r["recall_by_kind"].items():
        print(f"  {k:10} n={v['n']:3}  {v['recall_at_5']:.2f}")
    print("\nCauses des échecs :", r["failure_causes"] or "aucun")
    for f in r["failures"][:6]:
        print(f"  - {f['id']} [{f['kind']}] attendu {f['expected']} | obtenu {f['top3']}")
    print("\nFuites d'accès :", len(r["access_leaks"]))
    print("Score top-1, questions avec réponse :", r["top1_score_answerable"])
    print("Score top-1, questions hors corpus  :", r["top1_score_abstain"])
    qdrant_store.close()


if __name__ == "__main__":
    main()
