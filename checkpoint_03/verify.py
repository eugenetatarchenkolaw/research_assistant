"""Check the saved study against source offsets and the previous held-out run."""
import numpy as np
import pandas as pd

from checkpoint_02.corpus import ROOT
from .study import MODELS, OUT, read_rows, select, summarize


def check():
    questions = {q["question_id"]: q for q in read_rows(ROOT / "data/questions.jsonl")}
    groups = {s: {q["group"] for q in questions.values() if q["split"] == s} for s in ("dev", "test")}
    assert not groups["dev"] & groups["test"]
    winner = select()
    checked = 0
    for stage, count in [("direct", 143), ("funnel", 1000)]:
        chunks = read_rows(OUT / f"{stage}_corpus.jsonl")
        assert len(chunks) == len({c["chunk_id"] for c in chunks}) == count
        assert [c["i"] for c in chunks] == list(range(count))
        for split in (["dev", "test"] if stage == "direct" else ["test"]):
            qids = {qid for qid, q in questions.items() if q["split"] == split}
            assert len(qids) == (32 if split == "dev" else 28)
            for variant in (["original"] if stage == "direct" else ["original", "paraphrase", "typo", "both"]):
                candidates = {}
                names = ["BM25", *MODELS] if split == "dev" else ["BM25", winner]
                if stage == "direct" and split == "test":
                    names.append("GV-distill")
                for model in dict.fromkeys(names):
                    tag = "" if variant == "original" else "_" + variant
                    rows = read_rows(OUT / f"{stage}_{split}_{model}{tag}.jsonl")
                    assert len(rows) == len(qids) and {r["qid"] for r in rows} == qids
                    for r in rows:
                        q = questions[r["qid"]]
                        gold = {c["i"] for c in chunks if any(c["doc"] == e["document_id"] and
                                c["start"] <= e["start"] and c["end"] >= e["end"] for e in q["evidence"])}
                        assert gold and set(r["gold"]) == gold
                        assert (r["split"], r["group"], r["stage"], r["model"], r.get("variant","original")) == (
                            split, q["group"], stage, model, variant)
                        ranked = r["ranking"]
                        assert len(set(ranked)) == len(ranked) and all(0 <= i < count for i in ranked)
                        if stage == "funnel":
                            pool = r["candidates"]
                            assert len(set(pool)) == len(pool) == 100 and len(ranked) == 20
                            assert set(ranked) <= set(pool) and all(0 <= i < count for i in pool)
                            if model == "BM25":
                                assert ranked == pool[:20]
                                candidates[r["qid"]] = pool
                            else:
                                assert pool == candidates[r["qid"]]
                        elif model != "BM25":
                            assert len(ranked) == count
                        checked += 1
    # Compare every test question to checkpoint 02, not just a rounded mean.
    old = pd.read_csv(ROOT / "results/test_per_query.csv")
    old = old[(old.system == "selected") & (old.variant == "original")]
    now = summarize(read_rows(OUT / "direct_test_BM25.jsonl")).set_index("qid").sort_index()
    for k in (1, 5, 10):
        ref = old[old.k == k].set_index("question_id").sort_index()
        assert ref.index.tolist() == now.index.tolist()
        for m in ("hit", "mrr", "recall", "precision", "ndcg"):
            np.testing.assert_allclose(now[f"{m}@{k}"], ref[m], atol=1e-12)
    train = pd.read_csv(OUT / "train_subsets.csv")
    metrics = pd.read_csv(OUT / "learning.csv")
    ids = {s: {i for i,q in questions.items() if q["split"] == s} for s in groups}
    assert len(train) == 35 and train.seed.nunique() == 5 and len(metrics) == 35 * 28
    for seed, subs in train.groupby("seed"):
        prev = set()
        for row in subs[subs.regime == "original"].sort_values("fraction").itertuples():
            current = set(row.qids.split())
            assert prev <= current <= ids["dev"] and len(current) == round(row.fraction * 32)
            prev = current
        assert all(set(x.split()) == ids["dev"] for x in subs[subs.fraction == 1].qids)
    for row in train.itertuples():
        vals = metrics[(metrics.seed == row.seed) & (metrics.fraction == row.fraction) & (metrics.regime == row.regime)]
        assert len(vals) == 28 and set(vals.qid) == ids["test"] and (vals.n == len(row.qids.split())).all()
    assert np.isfinite(metrics[["mrr5", "hit5", "first_gold"]]).all().all()
    assert (metrics.hit5 == (metrics.first_gold <= 5)).all()
    pools = read_rows(OUT / f"funnel_test_{winner}.jsonl")
    audit = pd.read_csv(OUT / "prefilter.csv").set_index("qid")
    assert audit.index.is_unique and set(audit.index) == ids["test"]
    for row in pools:
        rank = next((i for i, cid in enumerate(row["candidates"], 1) if cid in row["gold"]), None)
        expected = audit.loc[row["qid"], "first_gold"]
        assert rank == (expected if expected <= 100 else None)
    for stage in ("direct", "funnel"):
        visible = pd.read_csv(OUT / f"{stage}_visibility.csv")
        manifest = read_rows(OUT / f"{stage}_corpus.jsonl")
        expected_pairs = {(r["qid"], manifest[i]["chunk_id"])
                          for r in read_rows(OUT / f"{stage}_test_{winner}.jsonl") for i in r["gold"]}
        assert len(visible) == len(expected_pairs) and set(zip(visible.qid, visible.chunk_id)) == expected_pairs
    timings = pd.read_csv(OUT / "latency.csv")
    assert set(timings.model) == {"BM25", *MODELS} and (timings.ms > 0).all()
    assert len(timings) == 36 and all(len(set(g.qid)) == 6 for _, g in timings.groupby("model"))
    assert len(set(timings.qid)) == 6 and set(timings.qid) <= ids["dev"]
    return checked


if __name__ == "__main__":
    print(f"Проверено ранжирований: {check()}. Сверены метрики BM25 и 35 обучений.")
