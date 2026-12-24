from datetime import datetime

from sqlalchemy import DateTime, func, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from app.domain import Hit


class Base(DeclarativeBase):
    pass


class Prediction(Base):
    __tablename__ = "predictions"
    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    question: Mapped[str]
    found: Mapped[bool]
    best_chunk: Mapped[str | None]
    best_score: Mapped[float | None]
    elapsed_ms: Mapped[float]


class Journal:
    def __init__(self, session: Session):
        self.session = session

    def save(self, question: str, hits: list[Hit], elapsed_ms: float) -> int:
        row = Prediction(
            question=question,
            found=bool(hits),
            best_chunk=hits[0].passage.chunk_id if hits else None,
            best_score=hits[0].score if hits else None,
            elapsed_ms=elapsed_ms,
        )
        self.session.add(row)
        self.session.flush()
        key = row.id
        self.session.commit()
        return key

    def page(self, found: bool | None, limit: int, offset: int) -> list[Prediction]:
        stmt = select(Prediction)
        if found is not None:
            stmt = stmt.where(Prediction.found == found)
        return list(
            self.session.scalars(stmt.order_by(Prediction.id.desc()).limit(limit).offset(offset))
        )

    def clear(self) -> int:
        result = self.session.query(Prediction).delete()
        self.session.commit()
        return result
