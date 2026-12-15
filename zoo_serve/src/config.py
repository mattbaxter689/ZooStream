from functools import lru_cache
from pathlib import Path
from pydantic import field_validator
from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
    YamlConfigSettingsSource,
    PydanticBaseSettingsSource,
)

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        yaml_file=BASE_DIR / "src/settings/app_settings.yaml"
    )

    # Local Storage
    database_path: Path = BASE_DIR / "data" / "zoo_serve.db"
    migrations_dir: Path = BASE_DIR / "migrations"

    # API
    cors_allow_origins: str = "*"
    api_key_header: str = "X-API-Key"
    api_key_pepper: str = "spicy-pepper"

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
        **kwargs: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            YamlConfigSettingsSource(settings_cls),
            init_settings,
            env_settings,
        )

    @field_validator("database_path", "migrations_dir", mode="after")
    @classmethod
    def resolve_path_relative_to_base(cls, value: Path) -> Path:
        if value.is_absolute():
            return value
        return BASE_DIR / value

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_allow_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
