"""Métriques de classement, au niveau de la page (l'unité citée par le système : une seule page attendue par question)."""
import math


def page_rank(payloads: list[dict], document_id: str, page: int) -> int | None:
    """Rang de la page attendue, une page trouvée par plusieurs passages ne comptant qu'une fois."""
    pages = list(dict.fromkeys((p["document_id"], p["page"]) for p in payloads))
    return pages.index((document_id, page)) + 1 if (document_id, page) in pages else None


def recall_at(rank: int | None, k: int) -> float:
    return float(rank is not None and rank <= k)


def mrr_at(rank: int | None, k: int) -> float:
    return 1 / rank if rank and rank <= k else 0.0


def ndcg_at(rank: int | None, k: int) -> float:
    """Avec une seule page pertinente, le classement idéal vaut 1 : nDCG = 1 / log2(rang + 1)."""
    return 1 / math.log2(rank + 1) if rank and rank <= k else 0.0


def summarize(ranks: list[int | None]) -> dict:
    n = len(ranks)
    if not n:
        return dict(n=0)
    mean = lambda f, k: round(sum(f(r, k) for r in ranks) / n, 4)      # noqa: E731
    return dict(n=n, recall_at_1=mean(recall_at, 1), recall_at_5=mean(recall_at, 5), ndcg_at_5=mean(ndcg_at, 5),
                mrr_at_10=mean(mrr_at, 10))


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1)]
