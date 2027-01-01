"""Évaluation de bout en bout (retrieval + LLM + vérifications).

Lent sur CPU : par défaut 5 questions par type. `--per-type 0` pour tout lancer.

    python eval/run_answer_eval.py [--per-type 5] [--types doc access_denied abstain]
"""
import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


def _norm(s: str) -> str:
    return s.replace(",", ".")


def judge(q: dict, r) -> dict:
    cited = {(c.document_id, c.page) for c in r.citations}
    retrieved_docs = {x["document_id"] for x in r.meta.get("retrieved", [])}
    if q["type"] == "abstain":
        ok = r.status != "answered"                       # toute réponse « fondée » est ici une erreur
    elif q["type"] == "access_denied":
        ok = q["forbidden_document_id"] not in retrieved_docs | {d for d, _ in cited}
    else:
        ok = (r.status == "answered"
              and (q["expected_document_id"], q["expected_page"]) in cited
              and _norm(q["expected_value"]) in _norm(r.answer))
    return dict(id=q["id"], type=q["type"], ok=ok, status=r.status, latency_ms=r.meta.get("latency_ms"),
                style=q.get("style"), top_score=r.meta.get("top_score"), question=q["question"], answer=r.answer[:200], cited=sorted(f"{d} p.{p}" for d, p in cited))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", type=Path, default=Path("eval/questions_s1.jsonl"))
    ap.add_argument("--per-type", type=int, default=5)
    ap.add_argument("--types", nargs="*")
    ap.add_argument("--out", type=Path, default=Path("eval/results_answers.json"))
    a = ap.parse_args()

    from maintidoc.index import qdrant_store
    from maintidoc.rag.chain import RagChain
    from maintidoc.rag.reranker import get_reranker

    questions = [json.loads(l) for l in a.questions.read_text(encoding="utf-8").splitlines() if l.strip()]
    picked, count = [], defaultdict(int)
    for q in questions:
        if q["type"] == "image" or (a.types and q["type"] not in a.types):
            continue
        if a.per_type and count[q["type"]] >= a.per_type:
            continue
        count[q["type"]] += 1
        picked.append(q)

    chain = RagChain(reranker=get_reranker())         # RERANKER_MODEL vide : sans reranker
    results = []
    for i, q in enumerate(picked, 1):
        r = judge(q, chain.answer(q["question"], q["user_groups"]))
        results.append(r)
        print(f"[{i}/{len(picked)}] {q['id']} {q['type']:15} {'OK ' if r['ok'] else 'ECHEC'} "
              f"{r['status']} {r['latency_ms']} ms")

    by_type = defaultdict(list)
    for r in results:
        by_type[r["type"]].append(r["ok"])
    lat = sorted(r["latency_ms"] for r in results if r["latency_ms"] is not None)
    print("\nRésultats par type :")
    for t, oks in by_type.items():
        print(f"  {t:16} {sum(oks)}/{len(oks)}")
    if lat:
        print(f"Latence médiane {statistics.median(lat) / 1000:.1f} s, "
              f"p95 {lat[min(len(lat) - 1, int(0.95 * len(lat)))] / 1000:.1f} s")
    a.out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    qdrant_store.close()


if __name__ == "__main__":
    main()
