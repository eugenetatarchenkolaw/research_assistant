"""Train a small relevance head on frozen cross-encoder features."""

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from checkpoint_02.evaluation import map_qrels, typo_query
from checkpoint_02.metrics import per_query_metrics
from checkpoint_02.retrieval import BM25Index
from checkpoint_02.splitters import ChunkConfig, split_corpus
from .models import Scorer
from .study import OUT, inputs

SEEDS = [17, 31, 43, 59, 73]
REGIMES = {"original": ("original",), "+paraphrase": ("original", "paraphrase"),
           "+typo": ("original", "typo"), "+both": ("original", "paraphrase", "typo")}


def prepare():
    docs, questions = inputs()
    chunks = split_corpus(docs, ChunkConfig("token", 256, 32))
    ids = [c.chunk_id for c in chunks]
    qrels = map_qrels(questions, chunks)
    index = BM25Index(chunks, 1.8, .35, "stem")
    encoder = Scorer("GV-distill")
    train, test = {}, {}
    for q in questions:
        qid = q["question_id"]
        gold = qrels[qid]
        if q["split"] == "test":
            feats = encoder.features(q["question"], [c.text for c in chunks])
            test[qid] = (feats, gold)
            continue
        # The same negatives across variants isolate changes in question wording.
        scores = index.scores(q["question"])
        negatives = sorted((i for i in range(len(ids)) if ids[i] not in gold),
                           key=lambda i: (-scores[i], ids[i]))[:6]
        positives = [i for i, cid in enumerate(ids) if cid in gold]
        if not positives:
            raise ValueError(f"No positive training pairs for {qid}")
        texts = [chunks[i].text for i in positives + negatives]
        variants = dict(original=q["question"], paraphrase=q["paraphrase"], typo=typo_query(q["question"]))
        train[qid] = {}
        for name, query in variants.items():
            feats = encoder.features(query, texts)
            # Pairwise logistic loss uses a positive-minus-negative feature vector.
            diffs = feats[:len(positives), None, :] - feats[None, len(positives):, :]
            train[qid][name] = diffs.flatten(0, 1)
    return train, test, ids


def learn(train, qids, variants, seed):
    torch.manual_seed(seed)
    delta = torch.cat([train[qid][v] for qid in qids for v in variants])
    head = torch.nn.Linear(delta.shape[1], 1, bias=False)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.01, weight_decay=.01)
    for _ in range(40):
        optimizer.zero_grad()
        loss = F.softplus(-head(delta)).mean()
        loss.backward()
        optimizer.step()
    return head.eval()


def run_learning():
    train, test, ids = prepare()
    OUT.mkdir(exist_ok=True)
    detail, samples = [], []
    # Keep the 28 held-out questions constant for every curve and every seed.
    for seed in SEEDS:
        order = np.random.default_rng(seed).permutation(sorted(train)).tolist()
        for fraction in [.10, .25, .50, 1.0]:
            qids = order[:max(1, round(fraction * len(order)))]
            for regime, variants in REGIMES.items():
                if fraction < 1 and regime != "original":
                    continue
                samples.append(dict(seed=seed, fraction=fraction, regime=regime, qids=" ".join(qids)))
                head = learn(train, qids, variants, seed)
                with torch.no_grad():
                    for qid, (feats, gold) in test.items():
                        scores = head(feats)[:, 0].tolist()
                        ranking = [cid for _, cid in sorted(zip(scores, ids), key=lambda x: (-x[0], x[1]))]
                        m = per_query_metrics(ranking, gold, 5)
                        detail.append(dict(seed=seed, fraction=fraction, regime=regime, n=len(qids),
                                           qid=qid, hit5=m["hit"], mrr5=m["mrr"],
                                           first_gold=next(i for i, cid in enumerate(ranking, 1) if cid in gold),
                                           top_chunk=ranking[0]))
    pd.DataFrame(detail).to_csv(OUT / "learning.csv", index=False)
    pd.DataFrame(samples).to_csv(OUT / "train_subsets.csv", index=False)


if __name__ == "__main__":
    run_learning()
