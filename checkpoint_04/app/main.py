from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from qdrant_client.http.exceptions import ApiException
from sqlalchemy import create_engine
from sqlalchemy.exc import SQLAlchemyError

from app.config import Settings
from app.delivery.routes import router
from app.domain import Retrieve
from app.infrastructure.search import build


def create_app(settings: Settings | None = None, service: Retrieve | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        config = settings or Settings()
        app.state.settings = config
        engine = create_engine(config.database_url, pool_pre_ping=True)
        app.state.engine = engine
        try:
            app.state.search = service or build(config)
            try:
                yield
            finally:
                app.state.search.index.close()
        finally:
            engine.dispose()

    api = FastAPI(
        title="Research Assistant",
        version="4.0",
        lifespan=lifespan,
        description="Задайте вопрос через /forward. Для истории получите JWT в /token "
        "и вставьте access_token в Authorize.",
    )
    api.include_router(router)

    @api.exception_handler(RequestValidationError)
    async def validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [{k: e[k] for k in ("loc", "msg", "type")} for e in exc.errors()]
        return JSONResponse({"detail": errors}, status_code=422)

    async def unavailable(request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse({"detail": "Хранилище недоступно"}, status_code=503)

    api.add_exception_handler(SQLAlchemyError, unavailable)
    api.add_exception_handler(ApiException, unavailable)
    return api


app = create_app()
