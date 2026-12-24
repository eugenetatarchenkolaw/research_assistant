from collections.abc import Iterator
from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.config import Settings
from app.domain import Retrieve


def settings(request: Request) -> Settings:
    return request.app.state.settings


def search(request: Request) -> Retrieve:
    return request.app.state.search


def session(request: Request) -> Iterator[Session]:
    with Session(request.app.state.engine) as db:
        yield db


Config = Annotated[Settings, Depends(settings)]
DB = Annotated[Session, Depends(session)]
Search = Annotated[Retrieve, Depends(search)]


def unauthorized() -> HTTPException:
    return HTTPException(
        401,
        "Проверьте логин, пароль или срок действия токена",
        headers={"WWW-Authenticate": "Bearer"},
    )


def admin(
    config: Config,
    credentials: Annotated[
        HTTPAuthorizationCredentials | None,
        Depends(HTTPBearer(auto_error=False, description="Вставьте access_token из POST /token")),
    ],
) -> str:
    if credentials is None:
        raise unauthorized()
    try:
        claims = jwt.decode(
            credentials.credentials,
            config.jwt_secret.get_secret_value(),
            algorithms=["HS256"],
            options={"require": ["exp", "sub"]},
        )
    except jwt.InvalidTokenError as exc:
        raise unauthorized() from exc
    if claims["sub"] != "admin":
        raise HTTPException(403, "Нужны права администратора")
    return "admin"


Admin = Annotated[str, Depends(admin)]
