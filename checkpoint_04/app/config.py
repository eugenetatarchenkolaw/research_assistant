from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    database_url: str
    jwt_secret: SecretStr = Field(min_length=32)
    admin_password: SecretStr = Field(min_length=12)
    qdrant_url: str = "http://localhost:6333"
    cache_dir: Path = Path(".cache")
    min_logit: float = Field(default=-1, allow_inf_nan=False)
