from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, SecretStr

from app.domain import Hit


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(
        min_length=1,
        max_length=512,
        pattern=r"^[^\x00]+$",
        examples=["Кого стандарт относит к высшему руководству?"],
    )
    top_k: int = Field(default=5, ge=1, le=20, strict=True)


class Answer(BaseModel):
    id: int
    results: list[Hit]
    message: str | None


class Info(BaseModel):
    purpose: str
    model: str
    revision: str
    min_logit: float


class Health(BaseModel):
    ready: bool


class Credentials(BaseModel):
    username: str = Field(max_length=100)
    password: SecretStr = Field(max_length=256)


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int = 1800


class Entry(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    created_at: datetime
    question: str
    found: bool
    best_chunk: str | None
    best_score: float | None
    elapsed_ms: float


class Stats(BaseModel):
    calls: int
    found: int
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None


class Deleted(BaseModel):
    deleted: int


class Error(BaseModel):
    detail: str
