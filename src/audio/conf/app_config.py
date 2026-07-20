"""Configuration used by the standalone audio service only.

Unrelated database, object-store, LLM, and example credentials were removed from
the repaired copy.  Secrets belong in deployment-specific environment variables,
not source defaults.
"""

from __future__ import annotations

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AvsModelConfig(BaseModel):
    MODEL_PATH: str = "./models"
    DISABLE_UPDATE: bool = True


class AppConfigs(BaseSettings):
    NAME: str = "cube-audio-repaired"
    LOG_LEVEL: str = "INFO"
    LOG_DIR: str = "./logs"
    LOG_FORMAT: str = "normal"
    APP_PORT: int = 8088
    DEBUG_MODE: bool = False
    CORS_ORIGINS: str = ""
    avs_model_config: AvsModelConfig = Field(default_factory=AvsModelConfig)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_nested_delimiter="__",
        extra="ignore",
    )

    def cors_origins(self) -> list[str]:
        return [value.strip() for value in self.CORS_ORIGINS.split(",") if value.strip()]


app_config = AppConfigs()


__all__ = ["AppConfigs", "AvsModelConfig", "app_config"]
