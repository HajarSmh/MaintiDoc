"""Adapte le reranker multilingue au corpus de maintenance. Fonctionne sur CPU ; un GPU est utilisé s'il est présent.

    python scripts/train_reranker.py                      -> models/reranker-maintidoc-v1
    python scripts/train_reranker.py --epochs 1 --limit 64      (essai rapide de la chaîne)

Perte par paire (RankNet) : le passage pertinent doit obtenir un score supérieur au négatif. La validation, sur des
manuels et des formulations jamais vus, choisit l'époque conservée. Le jeu de test n'est pas lu ici :
voir eval/run_rerank_eval.py pour la comparaison sans / origine / adapté.
"""
import argparse
import hashlib
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.nn.functional import softplus
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from maintidoc.rag.reranker import BASE_MODEL, MAX_LENGTH


def load(path: Path, limit: int = 0) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows[:limit] if limit else rows


def pair_scores(model, tokenizer, rows, device):
    """Scores (pertinent, négatif) d'un lot, calculés en une seule passe."""
    questions = [r["question"] for r in rows] * 2
    passages = [r["positive"] for r in rows] + [r["negative"] for r in rows]
    batch = tokenizer(questions, passages, truncation="only_second", max_length=MAX_LENGTH, padding=True,
                      return_tensors="pt").to(device)
    logits = model(**batch).logits.squeeze(-1)
    return logits[:len(rows)], logits[len(rows):]


@torch.no_grad()
def validate(model, tokenizer, rows, device, batch_size) -> dict:
    model.eval()
    wins, losses = [], []
    for i in range(0, len(rows), batch_size):
        pos, neg = pair_scores(model, tokenizer, rows[i:i + batch_size], device)
        wins += (pos > neg).tolist()
        losses += softplus(neg - pos).tolist()
    kinds = sorted({r["negative_kind"] for r in rows})
    return dict(pair_accuracy=sum(wins) / len(wins), loss=sum(losses) / len(losses),
                by_negative={k: sum(w for w, r in zip(wins, rows) if r["negative_kind"] == k)
                             / sum(r["negative_kind"] == k for r in rows) for k in kinds})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/reranker"))
    ap.add_argument("--base", default=BASE_MODEL)
    ap.add_argument("--out", type=Path, default=Path("models/reranker-maintidoc-v1"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="nombre d'exemples (essai rapide)")
    a = ap.parse_args()

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, val = load(a.data / "train.jsonl", a.limit), load(a.data / "val.jsonl", a.limit)
    tokenizer = AutoTokenizer.from_pretrained(a.base)
    model = AutoModelForSequenceClassification.from_pretrained(a.base, num_labels=1).to(device)
    steps = a.epochs * -(-len(train) // a.batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    warm = max(1, int(a.warmup * steps))
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / warm) * max(0.05, 1 - s / steps))

    before = validate(model, tokenizer, val, device, a.batch_size)
    print(f"{device} | {len(train)} exemples | avant : exactitude par paire {before['pair_accuracy']:.3f}")
    # L'état d'origine concourt aussi : si aucune époque ne fait mieux, rien n'est enregistré.
    best, history, started = (before["pair_accuracy"], -before["loss"]), [dict(epoch=0, **before)], time.perf_counter()
    saved = False
    for epoch in range(1, a.epochs + 1):
        model.train()
        random.shuffle(train)
        total = 0.0
        for i in range(0, len(train), a.batch_size):
            rows = train[i:i + a.batch_size]
            pos, neg = pair_scores(model, tokenizer, rows, device)
            loss = softplus(neg - pos).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            total += loss.item() * len(rows)
        result = validate(model, tokenizer, val, device, a.batch_size)
        history.append(dict(epoch=epoch, train_loss=total / len(train), **result))
        print(f"époque {epoch} | perte {total / len(train):.4f} | validation {result['pair_accuracy']:.3f} "
              f"{ {k: round(v, 2) for k, v in result['by_negative'].items()} } | {time.perf_counter() - started:.0f} s")
        score = (result["pair_accuracy"], -result["loss"])
        if score > best:
            best, saved = score, True
            a.out.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(a.out)
            tokenizer.save_pretrained(a.out)

    if not saved:
        print("Aucune époque ne dépasse le modèle d'origine sur la validation : rien n'est enregistré. "
              "C'est un résultat à rapporter tel quel.")
        return
    digest = hashlib.sha256((a.data / "train.jsonl").read_bytes()).hexdigest()[:12]
    info = dict(version=a.out.name, base_model=a.base, dataset=digest, trained_at=datetime.now(timezone.utc).isoformat(
        timespec="seconds"), device=device, seconds=round(time.perf_counter() - started), history=history,
        parameters={k: getattr(a, k) for k in ("epochs", "batch_size", "lr", "warmup", "seed", "limit")})
    (a.out / "maintidoc_version.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Modèle enregistré : {a.out}\nPour l'utiliser : RERANKER_MODEL={a.out.as_posix()}")


if __name__ == "__main__":
    main()
