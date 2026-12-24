"""Replay development questions without writing to the API journal."""

import json
from pathlib import Path

from app.config import Settings
from app.infrastructure.search import build


def evaluate() -> None:
    settings = Settings()
    settings.qdrant_url = ":memory:"
    service = build(settings)
    source = Path("../checkpoint_02/data/questions.jsonl")
    try:
        for line in source.read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            if row["split"] != "dev":
                continue
            question = row["question"]
            pool = service.index.candidates(question)
            scores = service.ranker.scores(question, pool)
            ranked = sorted(zip(scores, [p.chunk_id for p in pool], strict=True), reverse=True)
            print(json.dumps({"id": row["question_id"], "top5": ranked[:5]}), flush=True)
    finally:
        service.index.close()


if __name__ == "__main__":
    evaluate()
