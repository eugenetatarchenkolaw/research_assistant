from dataclasses import dataclass
from time import perf_counter
from typing import Protocol


@dataclass(frozen=True)
class Passage:
    chunk_id: str
    title: str
    pages: list[int]
    url: str
    text: str


@dataclass(frozen=True)
class Hit:
    passage: Passage
    score: float


class SearchIndex(Protocol):
    def candidates(self, question: str) -> list[Passage]: ...
    def ready(self) -> bool: ...
    def close(self) -> None: ...


class Ranker(Protocol):
    def scores(self, question: str, passages: list[Passage]) -> list[float]: ...


class History(Protocol):
    def save(self, question: str, hits: list[Hit], elapsed_ms: float) -> int: ...


class LongQuestion(ValueError):
    pass


@dataclass
class Retrieve:
    index: SearchIndex
    ranker: Ranker
    threshold: float

    def run(self, question: str, top_k: int, history: History) -> tuple[int, list[Hit]]:
        start = perf_counter()
        pool = self.index.candidates(question)
        scores = self.ranker.scores(question, pool)
        hits = [Hit(p, s) for p, s in zip(pool, scores, strict=True) if s >= self.threshold]
        hits.sort(key=lambda h: (-h.score, h.passage.chunk_id))
        hits = hits[:top_k]
        return history.save(question, hits, 1000 * (perf_counter() - start)), hits
