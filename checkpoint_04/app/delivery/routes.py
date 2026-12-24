from datetime import UTC, datetime, timedelta
from secrets import compare_digest

import jwt
import numpy as np
from fastapi import APIRouter, HTTPException, Query
from sqlalchemy import select

from app.domain import LongQuestion
from app.infrastructure.db import Journal, Prediction
from app.infrastructure.dependencies import DB, Admin, Config, Search, unauthorized
from app.infrastructure.search import MODEL

from .schemas import (
    Answer,
    Credentials,
    Deleted,
    Entry,
    Error,
    Health,
    Info,
    Question,
    Stats,
    Token,
)

router = APIRouter(responses={503: {"model": Error, "description": "Хранилище недоступно"}})
protected = APIRouter(tags=["История"], responses={401: {"model": Error}, 403: {"model": Error}})


@router.get("/info", summary="Корпус и версия модели")
def info(service: Search) -> Info:
    return Info(
        purpose="Поиск фрагментов в ГОСТ Р ИСО 9000, 9001 и 10013 по BM25 с повторным ранжированием",
        model=MODEL["repository"],
        revision=MODEL["revision"],
        min_logit=service.threshold,
    )


@router.get("/health", summary="Проверить таблицу истории и индекс")
def health(db: DB, service: Search) -> Health:
    db.execute(select(Prediction.id).limit(1))
    if not service.index.ready():
        raise HTTPException(503, "Индекс неполон")
    return Health(ready=True)


@router.post(
    "/forward",
    summary="Найти фрагменты и оценить их релевантность",
    responses={400: {"model": Error}},
)
@router.post("/retrieve", summary="Тот же поиск, что и /forward", responses={400: {"model": Error}})
def forward(body: Question, db: DB, service: Search) -> Answer:
    """score хранит логит multi-L12. Пустой список означает, что ни один кандидат не прошёл отбор."""
    try:
        key, hits = service.run(body.question, body.top_k, Journal(db))
    except LongQuestion as exc:
        raise HTTPException(400, "Сократите вопрос до 128 токенов с учётом служебных") from exc
    return Answer(
        id=key, results=hits, message=None if hits else "В корпусе нет подходящего фрагмента."
    )


@router.post("/token", summary="Получить JWT на 30 минут", responses={401: {"model": Error}})
def login(body: Credentials, config: Config) -> Token:
    if (
        not compare_digest(
            body.password.get_secret_value().encode(),
            config.admin_password.get_secret_value().encode(),
        )
        or body.username != "admin"
    ):
        raise unauthorized()
    expiry = datetime.now(UTC) + timedelta(minutes=30)
    return Token(
        access_token=jwt.encode(
            {"sub": "admin", "exp": expiry}, config.jwt_secret.get_secret_value(), algorithm="HS256"
        )
    )


@protected.get("/history", summary="Последние запросы по убыванию id")
def history(
    db: DB,
    user: Admin,
    found: bool | None = None,
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
) -> list[Entry]:
    return [Entry.model_validate(row) for row in Journal(db).page(found, limit, offset)]


@protected.get("/history/{key}", summary="Открыть запись", responses={404: {"model": Error}})
def entry(key: int, db: DB, user: Admin) -> Entry:
    row = db.get(Prediction, key)
    if row is None:
        raise HTTPException(404, "Такой записи нет")
    return Entry.model_validate(row)


@protected.delete("/history", summary="Удалить все записи и обнулить статистику")
def clear(db: DB, user: Admin) -> Deleted:
    return Deleted(deleted=Journal(db).clear())


@router.get("/stats", summary="Число запросов и квантили времени поиска")
def stats(db: DB) -> Stats:
    rows = db.execute(select(Prediction.found, Prediction.elapsed_ms)).all()
    times = [r.elapsed_ms for r in rows]
    p50, p95, p99 = np.percentile(times, [50, 95, 99]).tolist() if times else (None, None, None)
    return Stats(
        calls=len(rows), found=sum(r.found for r in rows), p50_ms=p50, p95_ms=p95, p99_ms=p99
    )


router.include_router(protected)
