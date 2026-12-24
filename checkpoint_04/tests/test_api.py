import os
from collections.abc import Iterator
from pathlib import Path
from time import time

import jwt
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.config import Settings
from app.domain import LongQuestion, Passage, Retrieve
from app.main import create_app


class Sample:
    def candidates(self, question: str) -> list[Passage]:
        return [Passage(str(i), "Пример", [1], "https://example.org", str(i)) for i in range(3)]

    def scores(self, question: str, passages: list[Passage]) -> list[float]:
        if question == "long":
            raise LongQuestion
        return [-3, -1, -2] if question == "нет" else [-1, 2, 5]

    def ready(self) -> bool:
        return True

    def close(self) -> None:
        pass


@pytest.fixture
def config(tmp_path: Path) -> Settings:
    url = f"sqlite:///{tmp_path.as_posix()}/test.db"
    cfg = Config("alembic.ini")
    cfg.attributes["url"] = url
    command.upgrade(cfg, "head")
    command.downgrade(cfg, "base")
    command.upgrade(cfg, "head")
    return Settings(
        database_url=url,
        admin_password=SecretStr("test-password"),
        jwt_secret=SecretStr("test" * 10),
        qdrant_url=":memory:",
        min_logit=-1,
    )


def open_client(config: Settings) -> TestClient:
    return TestClient(create_app(config, Retrieve(Sample(), Sample(), 0)))


@pytest.fixture
def api(config: Settings) -> Iterator[TestClient]:
    with open_client(config) as client:
        yield client


def auth(api: TestClient) -> dict[str, str]:
    response = api.post("/token", json={"username": "admin", "password": "test-password"})
    assert response.status_code == 200
    return {"Authorization": "Bearer " + response.json()["access_token"]}


def test_docs(api: TestClient) -> None:
    assert "ГОСТ" in api.get("/info").json()["purpose"]
    assert api.get("/health").json() == {"ready": True}
    assert api.get("/docs").status_code == 200
    assert api.get("/openapi.json").json()["paths"]["/history"]["delete"]["security"]


@pytest.mark.parametrize("path", ["/forward", "/retrieve"])
def test_search(api: TestClient, path: str) -> None:
    r = api.post(path, json={"question": " Где? ", "top_k": 1})
    assert r.status_code == 200
    assert [x["score"] for x in r.json()["results"]] == [5]
    assert api.get("/history/1", headers=auth(api)).json()["question"] == "Где?"
    assert api.get("/stats").json()["p95_ms"] >= 0
    assert api.post(path, json={"question": "нет"}).json()["results"] == []
    assert api.get("/stats").json()["found"] == 1
    assert api.post(path, json={"question": "long"}).status_code == 400


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"question": " "},
        {"question": "x", "top_k": 0},
        {"question": "x", "top_k": 21},
        {"question": "x", "top_k": True},
    ],
)
def test_validation(api: TestClient, data: dict[str, object]) -> None:
    assert api.post("/forward", json=data).status_code == 422
    assert api.get("/stats").json()["calls"] == 0


def test_pages(api: TestClient) -> None:
    headers = auth(api)
    assert api.get("/history?found=true", headers=headers).json() == []
    for q in ["а", "нет", "б", "в", "нет", "г"]:
        api.post("/forward", json={"question": q})
    ids: list[int] = []
    for offset in [0, 2]:
        page = api.get(f"/history?found=true&limit=2&offset={offset}", headers=headers)
        ids.extend(row["id"] for row in page.json())
    assert ids == [6, 4, 3, 1]
    for args in ["limit=0", "offset=-1"]:
        assert api.get("/history?" + args, headers=headers).status_code == 422


def test_access_and_restart(config: Settings) -> None:
    with open_client(config) as client:
        assert (
            client.post("/token", json={"username": "admin", "password": "wrong"}).status_code
            == 401
        )
        headers = auth(client)
        client.post("/forward", json={"question": "пример"})
        assert client.delete("/history").status_code == 401
        assert client.get("/history").status_code == 401
        key = config.jwt_secret.get_secret_value()
        for subject, delta, secret, status in [
            ("admin", -60, key, 401),
            ("reader", 60, key, 403),
            ("admin", 60, "z" * 40, 401),
        ]:
            token = jwt.encode(
                {"sub": subject, "exp": int(time()) + delta}, secret, algorithm="HS256"
            )
            assert (
                client.delete("/history", headers={"Authorization": "Bearer " + token}).status_code
                == status
            )
    with open_client(config) as client:
        assert client.get("/history/1", headers=headers).status_code == 200
        assert client.delete("/history", headers=headers).json() == {"deleted": 1}
    with open_client(config) as client:
        assert client.get("/history", headers=headers).json() == []
        assert client.get("/history/1", headers=headers).status_code == 404
        assert client.get("/stats").json()["p50_ms"] is None


@pytest.mark.skipif(os.getenv("REAL_MODEL") != "1", reason="Требуются PDF и веса")
def test_gost(config: Settings) -> None:
    with TestClient(create_app(config)) as client:
        r = client.post(
            "/forward", json={"question": "Кого стандарт относит к высшему руководству?"}
        )
        assert r.status_code == 200
        hit = r.json()["results"][0]
        print(hit["passage"]["chunk_id"], hit["score"], hit["passage"]["pages"])
        assert 12 in hit["passage"]["pages"]
        assert hit["passage"]["chunk_id"].startswith("gost_9000_2015:")
        assert (
            client.post("/retrieve", json={"question": "Как приготовить борщ?"}).json()["results"]
            == []
        )
