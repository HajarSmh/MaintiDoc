"""Compare la recherche sans reranker, avec le reranker d'origine et avec le reranker adapté (sans LLM).

    python eval/run_rerank_eval.py --adapted models/reranker-maintidoc-v1

Les trois variantes reclassent EXACTEMENT les mêmes candidats. Deux jeux, tous deux limités aux manuels de test :
- « formulations nouvelles » : data/reranker/test.jsonl ;
- « jeu de référence » : questions de eval/questions_s1.jsonl.
Arrêter l'API avant de lancer (Qdrant local n'accepte qu'un processus).
"""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from maintidoc.config import settings
from maintidoc.rag import retriever
from maintidoc.rag.reranker import BASE_MODEL, Reranker

try:
    from eval.metrics import page_rank, percentile, summarize
except ImportError:                         # lancé par « python eval/run_rerank_eval.py »
    from metrics import page_rank, percentile, summarize

GROUPS = ["techniciens"]


def load_questions(data: Path, benchmark: Path) -> list[dict]:
    rows = [json.loads(line) for line in (data / "test.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    out = [dict(set="formulations nouvelles", question=r["question"], kind=r["kind"], document_id=r["document_id"],
                page=r["page"]) for r in rows]
    test_docs = {r["document_id"] for r in rows}
    for line in benchmark.read_text(encoding="utf-8").splitlines():
        q = json.loads(line) if line.strip() else {}
        if q.get("expected_document_id") in test_docs and q["type"] in ("doc", "doc_scanned"):
            text = q["question"].lower()
            kind = next((k for k in ("signifi", "seuil", "filtre", "puissance") if k in text), "autre")
            out.append(dict(set="jeu de référence", question=q["question"], document_id=q["expected_document_id"],
                            kind="signification" if kind == "signifi" else kind, page=q["expected_page"]))
    return out


def evaluate(questions: list[dict], rerankers: dict[str, Reranker | None], candidates: int) -> dict:
    ranks, times = {n: defaultdict(list) for n in rerankers}, {n: [] for n in rerankers}
    details = []
    for q in questions:
        pool = [p.payload for p in retriever.retrieve(q["question"], GROUPS, k=candidates)]
        row = dict(q)
        for name, reranker in rerankers.items():
            started = time.perf_counter()
            ordered = pool
            if reranker:
                scores = reranker.scores(q["question"], pool)
                ordered = [p for _, p in sorted(zip(scores, pool), key=lambda x: -x[0])]
                times[name].append((time.perf_counter() - started) * 1000)
            rank = page_rank(ordered, q["document_id"], q["page"])
            row[name] = rank
            for key in (q["set"], f"{q['set']} / {q['kind']}"):
                ranks[name][key].append(rank)
        details.append(row)
    return dict(
        candidates=candidates, embed_model=settings.embed_model,
        models={n: (r.version if r else None) for n, r in rerankers.items()},
        results={n: {k: summarize(v) for k, v in by.items()} for n, by in ranks.items()},
        rerank_ms={n: dict(median=round(percentile(t, .5)), p95=round(percentile(t, .95))) for n, t in times.items() if t},
        degraded=[d for d in details if "adapté" in d and (d["adapté"] or 99) > (d["sans"] or 99)],
        details=details)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapted", type=Path, default=Path("models/reranker-maintidoc-v1"))
    ap.add_argument("--base", default=BASE_MODEL)
    ap.add_argument("--data", type=Path, default=Path("data/reranker"))
    ap.add_argument("--questions", type=Path, default=Path("eval/questions_s1.jsonl"))
    ap.add_argument("--candidates", type=int, default=settings.rerank_candidates)
    ap.add_argument("--out", type=Path, default=Path("eval/results_rerank.json"))
    a = ap.parse_args()

    from maintidoc.index import qdrant_store
    rerankers = {"sans": None, "origine": Reranker(a.base)}
    if a.adapted.is_dir():
        rerankers["adapté"] = Reranker(str(a.adapted))
    else:
        print(f"[avertissement] {a.adapted} absent : lancez scripts/train_reranker.py. Comparaison limitée à deux variantes.")
    report = evaluate(load_questions(a.data, a.questions), rerankers, a.candidates)
    a.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("| Jeu | Variante | n | nDCG@5 | MRR@10 | Recall@1 | Recall@5 |\n|---|---|---|---|---|---|---|")
    for subset in ("formulations nouvelles", "jeu de référence", "jeu de référence / signification"):
        for name, by in report["results"].items():
            s = by.get(subset)
            if s:
                print(f"| {subset} | {name} | {s['n']} | {s['ndcg_at_5']:.2f} | {s['mrr_at_10']:.2f} | "
                      f"{s['recall_at_1']:.2f} | {s['recall_at_5']:.2f} |")
    print("Temps de reclassement (ms) :", report["rerank_ms"])
    print("Questions dégradées par l'adaptation :", len(report["degraded"]))
    qdrant_store.close()


if __name__ == "__main__":
    main()
