import pytest
from qdrant_client import QdrantClient

from app.domain import Passage
from app.infrastructure.search import COLLECTION, SparseIndex
from checkpoint_02.retrieval import BM25Index
from checkpoint_02.splitters import Chunk


def test_sparse_bm25() -> None:
    chunks = [
        Chunk(str(i), "sample", 0, len(t), t, (1,), len(t.split()))
        for i, t in enumerate(["документ документ", "описание документа", "стандарт"])
    ]
    passages = [Passage(c.chunk_id, "Стандарт", [1], "https://example.org", c.text) for c in chunks]
    client = QdrantClient(":memory:")
    index = SparseIndex(client, chunks, passages)
    try:
        reference = BM25Index(chunks, 1.8, 0.35, "stem")
        q = "документы"
        expected = [c.chunk_id for c, _ in reference.search(q)]
        assert [c.chunk_id for c in index.candidates(q)] == expected == ["0", "1"]
        assert index.candidates("фотосинтез") == []
        assert SparseIndex(client, chunks, passages).ready()
        assert client.count(COLLECTION).count == 3
        assert reference.scores(q)[0] == pytest.approx(reference.scores("документ")[0])
    finally:
        index.close()
