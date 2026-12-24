"""Measure abstention and full evidence coverage on saved development rankings."""

import json
from pathlib import Path


def evaluate_thresholds() -> None:
    source = Path("../checkpoint_02/data/questions.jsonl")
    labels = {
        q["question_id"]: q["evidence"]
        for q in map(json.loads, source.read_text(encoding="utf8").splitlines())
        if q["split"] == "dev"
    }
    rows = [
        json.loads(line) for line in Path("dev.jsonl").read_text(encoding="utf-8-sig").splitlines()
    ]
    if len(rows) != len(labels) or {r["id"] for r in rows} != labels.keys():
        raise ValueError("Expected one ranking for each development question")
    for threshold in [float("-inf"), -2, -1, 0]:
        empty: list[str] = []
        hits = 0
        for row in rows:
            selected = [key for score, key in row["top5"] if score >= threshold]
            if not selected:
                empty.append(row["id"])
            for key in selected:
                doc, span = key.split(":")
                start, end = map(int, span.split("-"))
                if any(
                    e["document_id"] == doc and start <= e["start"] and e["end"] <= end
                    for e in labels[row["id"]]
                ):
                    hits += 1
                    break
        print(f"{threshold=}, hits={hits}/{len(rows)}, {empty=}")


if __name__ == "__main__":
    evaluate_thresholds()
