import hashlib
import json
from pathlib import Path
from threading import Lock

import numpy as np
import onnxruntime as ort
import requests
from qdrant_client import QdrantClient, models
from tokenizers import Tokenizer

from app.config import Settings
from app.domain import LongQuestion, Passage, Retrieve
from checkpoint_02.corpus import corpus_fingerprint, load_corpus
from checkpoint_02.retrieval import BM25Index, tokenize
from checkpoint_02.splitters import Chunk

RESULTS = Path(__file__).resolve().parents[3] / "checkpoint_03/results"
GRAPH = "onnx/model_qint8_avx512_vnni.onnx"
COLLECTION = "gost_bm25_v1"
META = json.loads((RESULTS / "environment.json").read_text(encoding="utf8"))
MODEL = META["models"]["multi-L12"]


def weights(root: Path, name: str) -> Path:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    expected = MODEL["files"][name]["sha256"]
    if not path.exists():
        url = f"https://huggingface.co/{MODEL['repository']}/resolve/{MODEL['revision']}/{name}"
        tmp = path.with_suffix(".part")
        with requests.get(url, stream=True, timeout=(15, 120)) as response, tmp.open("wb") as f:
            response.raise_for_status()
            for block in response.iter_content(1048576):
                f.write(block)
        verify(tmp, expected)
        tmp.replace(path)
    verify(path, expected)
    return path


def verify(path: Path, expected: str) -> None:
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch: {path}")


class MiniLM:
    def __init__(self, root: Path):
        self.tokenizer = Tokenizer.from_file(str(weights(root, "tokenizer.json")))
        self.tokenizer.enable_truncation(max_length=256, strategy="only_second")
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("<pad>"), pad_token="<pad>")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(
            str(weights(root, GRAPH)), options, providers=["CPUExecutionProvider"]
        )
        self.lock = Lock()

    def scores(self, question: str, passages: list[Passage]) -> list[float]:
        if len(self.tokenizer.encode(question).ids) > 128:
            raise LongQuestion
        scores: list[float] = []
        with self.lock:
            for i in range(0, len(passages), 12):
                pairs = [(question, p.text) for p in passages[i : i + 12]]
                batch = self.tokenizer.encode_batch(pairs)
                arrays = {
                    "input_ids": [b.ids for b in batch],
                    "attention_mask": [b.attention_mask for b in batch],
                    "token_type_ids": [b.type_ids for b in batch],
                }
                feed = {
                    v.name: np.asarray(arrays[v.name], dtype=np.int64)
                    for v in self.session.get_inputs()
                }
                logits = np.asarray(self.session.run(None, feed)[0])
                if logits.shape != (len(batch), 1) or not np.isfinite(logits).all():
                    raise RuntimeError("Invalid multi-L12 output")
                scores.extend(logits[:, 0].tolist())
        return scores


class SparseIndex:
    def __init__(self, client: QdrantClient, chunks: list[Chunk], passages: list[Passage]):
        self.client = client
        self.passages = passages
        bm = BM25Index(chunks, 1.8, 0.35, "stem")
        self.vocabulary = {word: i for i, word in enumerate(sorted(bm.postings))}
        vectors = [models.SparseVector(indices=[], values=[]) for _ in chunks]
        for word, (rows, tf) in bm.postings.items():
            values = bm.idf[word] * tf * 2.8 / (tf + bm.norm[rows])
            for row, value in zip(rows, values, strict=True):
                vectors[row].indices.append(self.vocabulary[word])
                vectors[row].values.append(float(value))
        if not client.collection_exists(COLLECTION):
            client.create_collection(
                COLLECTION,
                vectors_config={},
                sparse_vectors_config={"bm25": models.SparseVectorParams()},
            )
        for start in range(0, len(vectors), 100):
            client.upsert(
                COLLECTION,
                points=[
                    models.PointStruct(id=i, vector={"bm25": vectors[i]})
                    for i in range(start, min(start + 100, len(vectors)))
                ],
                wait=True,
            )
        if not self.ready():
            raise RuntimeError("Unexpected Qdrant index size")

    def candidates(self, question: str) -> list[Passage]:
        ids = sorted(
            {self.vocabulary[t] for t in tokenize(question, "stem") if t in self.vocabulary}
        )
        if not ids:
            return []
        query = models.SparseVector(indices=ids, values=[1.0] * len(ids))
        points = self.client.query_points(
            COLLECTION, query=query, using="bm25", limit=100, with_payload=False
        ).points
        return [self.passages[int(p.id)] for p in points if p.score > 0]

    def ready(self) -> bool:
        return self.client.count(COLLECTION, exact=True).count == len(self.passages)

    def close(self) -> None:
        self.client.close()


def build(settings: Settings) -> Retrieve:
    docs, _ = load_corpus()
    if corpus_fingerprint(docs) != META["corpus_sha256"]:
        raise ValueError("Corpus differs from checkpoint 03")
    by_id = {d.document_id: d for d in docs}
    chunks = []
    passages = []
    for line in (RESULTS / "funnel_corpus.jsonl").read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        d = by_id[row["doc"]]
        start, end = row["start"], row["end"]
        text = d.text[start:end]
        chunks.append(
            Chunk(row["chunk_id"], d.document_id, start, end, text, tuple(row["pages"]), 96)
        )
        passages.append(
            Passage(
                row["chunk_id"],
                d.title,
                row["pages"],
                f"{d.source_url}#page={row['pages'][0]}",
                text,
            )
        )
    ranker = MiniLM(settings.cache_dir)
    client = QdrantClient(location=settings.qdrant_url, timeout=10)
    return Retrieve(SparseIndex(client, chunks, passages), ranker, settings.min_logit)
