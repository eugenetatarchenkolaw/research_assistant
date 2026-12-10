"""Run the direct comparison, freeze the development winner, then evaluate the funnel."""
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import argparse
import json

import numpy as np
import pandas as pd
from checkpoint_02.corpus import ROOT, TOKEN_RE, corpus_fingerprint, load_corpus
from checkpoint_02.evaluation import load_questions, map_qrels, typo_query
from checkpoint_02.metrics import per_query_metrics
from checkpoint_02.retrieval import BM25Index
from checkpoint_02.splitters import Chunk, ChunkConfig, split_corpus
from .models import MODELS, Scorer

OUT = Path(__file__).resolve().parent / "results"


def inputs():
    docs, _ = load_corpus()
    prev = json.loads((ROOT / "results/selection.json").read_text())
    if (corpus_fingerprint(docs) != prev["corpus_sha256"] or
            sha256((ROOT / "data/questions.jsonl").read_bytes()).hexdigest() != prev["questions_sha256"]):
        raise ValueError("Checkpoint 02 corpus or questions changed")
    return docs, load_questions(docs)


def thousand(docs, count=1000, width=96):
    words = [list(TOKEN_RE.finditer(d.text)) for d in docs]
    quotas = np.array([len(x) for x in words]) * count / sum(map(len, words))
    sizes = np.floor(quotas).astype(int)
    sizes[np.argsort(-(quotas - sizes), kind="stable")[:count - sizes.sum()]] += 1
    chunks = []
    for doc, tokens, n in zip(docs, words, sizes):
        starts = np.linspace(0, len(tokens) - width, n).round().astype(int)
        if starts[0] != 0 or not np.all((np.diff(starts) > 0) & (np.diff(starts) <= width)):
            raise ValueError("Invalid window allocation")
        for i in starts:
            start, end = tokens[i].start(), tokens[i + width - 1].end()
            pages = tuple(p.number for p in doc.pages if p.start < end and start < p.end)
            chunks.append(Chunk(f"{doc.document_id}:{start}-{end}", doc.document_id,
                                start, end, doc.text[start:end], pages, width))
    if len({c.chunk_id for c in chunks}) != count:
        raise ValueError("Unexpected number of distinct spans")
    return chunks


def bm_order(index, query):
    scores = index.scores(query)
    return sorted(range(len(scores)), key=lambda i: (-scores[i], index.chunks[i].chunk_id))


def elapsed(start):
    return round(1000 * (perf_counter() - start), 3)


def write_rows(path, rows):
    temp = path.with_suffix(".tmp")
    temp.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    temp.replace(path)


def run(chunks, questions, model, stage, split, variant="original"):
    """Store compact ranked indices; the corpus manifest resolves source locations."""
    OUT.mkdir(exist_ok=True)
    ids = [c.chunk_id for c in chunks]
    id_to_i = {cid: i for i, cid in enumerate(ids)}
    qrels = map_qrels(questions, chunks)
    scorer = None if model == "BM25" else Scorer(model)
    bm = BM25Index(chunks, 1.8, .35, "stem")
    rows = []
    for q in questions:
        query = {"original": q["question"], "paraphrase": q["paraphrase"],
                 "typo": typo_query(q["question"]), "both": typo_query(q["paraphrase"])}[variant]
        t = perf_counter()
        if stage == "funnel":
            order = bm_order(bm, query)
        elif scorer is None:
            order = [id_to_i[c.chunk_id] for c, _ in bm.search(query, len(chunks))]
        else:
            order = list(range(len(chunks)))
        candidates = order[:100] if stage == "funnel" else order
        first_ms = elapsed(t)
        t = perf_counter()
        if scorer:
            logits = scorer.scores(query, [chunks[i].text for i in candidates])
            order = [i for _, i in sorted(zip(logits, candidates), key=lambda s: (-s[0], ids[s[1]]))]
        else:
            order = candidates
        rerank_ms = elapsed(t)
        rows.append(dict(qid=q["question_id"], group=q["group"], split=split, model=model, stage=stage, variant=variant,
                         gold=[id_to_i[c] for c in qrels[q["question_id"]]],
                         candidates=candidates if stage == "funnel" else None,
                         ranking=order[:20] if stage == "funnel" else order,
                         first_ms=first_ms, rerank_ms=rerank_ms))
    suffix = "" if variant == "original" else "_" + variant
    write_rows(OUT / f"{stage}_{split}_{model}{suffix}.jsonl", rows)
    print(f"{stage}/{split}/{model}/{variant}: {len(rows)} questions", flush=True)
    return rows


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def summarize(rows):
    data = []
    for r in rows:
        ms = r["first_ms"] + r["rerank_ms"]
        values = {"model": r["model"], "qid": r["qid"], "ms": ms}
        for k in (1, 5, 10, 20):
            for key, value in per_query_metrics(r["ranking"], r["gold"], k).items():
                if key != "addressable":
                    values[f"{key}@{k}"] = value
        data.append(values)
    return pd.DataFrame(data)


def select():
    rows = [r for model in MODELS for r in read_rows(OUT / f"direct_dev_{model}.jsonl")]
    dev = summarize(rows).groupby("model").mean(numeric_only=True).reset_index()
    return dev.sort_values(["hit@5", "mrr@5", "model"], ascending=[False, False, True]).iloc[0]["model"]


def visible_gold(tokenizer, chunks, questions):
    rows = []
    qrels = map_qrels(questions, chunks)
    by_id = {c.chunk_id: c for c in chunks}
    for q in questions:
        for cid in qrels[q["question_id"]]:
            c = by_id[cid]
            enc = tokenizer.encode(q["question"], c.text)
            offsets = [end for (_, end), seq in zip(enc.offsets, enc.sequence_ids) if seq == 1]
            visible_end = c.start + max(offsets)
            visible = any(e["document_id"] == c.document_id and c.start <= e["start"] and
                          e["end"] <= visible_end for e in q["evidence"])
            rows.append(dict(qid=q["question_id"], chunk_id=cid, visible=visible))
    return rows


def audit_candidates(chunks, questions):
    index = BM25Index(chunks, 1.8, .35, "stem")
    gold = map_qrels(questions, chunks)
    rows = []
    for q in questions:
        scores = index.scores(q["question"])
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], chunks[i].chunk_id))
        rank = next(j for j, i in enumerate(order, 1) if chunks[i].chunk_id in gold[q["question_id"]])
        rows.append(dict(qid=q["question_id"], first_gold=rank, positive_scores=int((scores > 0).sum())))
    pd.DataFrame(rows).to_csv(OUT / "prefilter.csv", index=False)


def benchmark():
    """Sequential warmed inference on the same six development questions."""
    docs, questions = inputs()
    chunks = split_corpus(docs, ChunkConfig("token", 256, 32))
    passages = [c.text for c in chunks]
    dev = [q for q in questions if q["split"] == "dev"]
    sample = [q for d in docs for q in [x for x in dev if x["document_id"] == d.document_id][:2]]
    bm = BM25Index(chunks, 1.8, .35, "stem")
    times = []
    for name in ["BM25", *MODELS]:
        scorer = None if name == "BM25" else Scorer(name)
        for i, q in enumerate([sample[0], *sample]):
            start = perf_counter()
            if scorer:
                scores = scorer.scores(q["question"], passages)
                sorted(range(len(scores)), key=lambda j: (-scores[j], chunks[j].chunk_id))
            else:
                bm.search(q["question"], len(chunks))
            if i:  # Exclude the first query used for warm-up.
                times.append(dict(model=name, qid=q["question_id"], ms=elapsed(start)))
        del scorer
    pd.DataFrame(times).to_csv(OUT / "latency.csv", index=False)


def study(phase, model=None):
    if phase == "bench":
        benchmark()
        return
    docs, questions = inputs()
    old = split_corpus(docs, ChunkConfig("token", 256, 32))
    dev = [q for q in questions if q["split"] == "dev"]
    test = [q for q in questions if q["split"] == "test"]
    if phase in {"dev", "all"}:
        for name in ([model] if model else ["BM25", *MODELS]):
            run(old, dev, name, "direct", "dev")
    if phase in {"test", "all"}:
        winner = select()
        small = thousand(docs)
        audit_candidates(small, test)
        for label, corpus in [("direct", old), ("funnel", small)]:
            manifest = [dict(i=i, chunk_id=c.chunk_id, doc=c.document_id, pages=c.pages, start=c.start, end=c.end)
                        for i, c in enumerate(corpus)]
            write_rows(OUT / f"{label}_corpus.jsonl", manifest)
            names = ["BM25", winner, "GV-distill"] if label == "direct" else ["BM25", winner]
            for name in dict.fromkeys(names):
                run(corpus, test, name, label, "test")
        tokenizer = Scorer(winner).tokenizer
        for label, corpus in [("direct", old), ("funnel", small)]:
            pd.DataFrame(visible_gold(tokenizer, corpus, test)).to_csv(OUT / f"{label}_visibility.csv", index=False)
        for variant in ["paraphrase", "typo", "both"]:
            for name in ["BM25", winner]:
                run(small, test, name, "funnel", "test", variant)
    if phase == "all":
        benchmark()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["dev", "test", "bench", "all"])
    parser.add_argument("--model", choices=["BM25", *MODELS])
    args = parser.parse_args()
    study(args.phase, args.model)
