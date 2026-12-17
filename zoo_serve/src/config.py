from functools import lru_cache
from pathlib import Path
from pydantic import field_validator
from typing import Literal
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

    model_source: Literal["mlflow", "azureml"] = "mlflow"

    base_model_id: str = "Qwen/Qwen2.5-1.5B-Instruct"
    base_model_dir: Path = BASE_DIR / "qwen_model"

    # Local Storage
    model_dir: Path = BASE_DIR / "model_cache"
    database_path: Path = BASE_DIR / "data" / "zoo_serve.db"
    migrations_dir: Path = BASE_DIR / "migrations"

    # API
    cors_allow_origins: str = "*"
    api_key_header: str = "X-API-Key"
    api_key_pepper: str = "spicy-pepper"
    api_host: str = "localhost"
    api_port: int = 8000

    # MlFlow and Azure
    azure_subscription_id: str | None = None
    azure_resource_group: str | None = None
    azure_workspace_name: str | None = None
    azureml_model_name: str | None = None

    mlflow_tracking_uri: str | None = None
    mlflow_model_uri: str | None = None

    # CPU inference
    torch_dtype: Literal["float32", "bfloat16", "float16"] = "bfloat16"
    torch_num_threads: int | None = None
    max_concurrent_generations: int = 1
    default_max_new_tokens: int = 256
    max_new_tokens_limit: int = 512

    # Log generation
    default_log_lines: int = 6
    max_log_lines: int = 15
    tokens_per_log_line: int = 80

    # TRL prompt/completion data
    use_chat_template: bool = True
    prompt_template: str = "{instruction}"
    eos_token: str = "<|im_end|>"

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        **kwargs: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            env_settings,
            YamlConfigSettingsSource(settings_cls),
            dotenv_settings,
        )

    @field_validator(
        "database_path", "migrations_dir", "model_dir", "base_model_dir", mode="after"
    )
    @classmethod
    def resolve_path_relative_to_base(cls, value: Path) -> Path:
        if value.is_absolute():
            return value
        return BASE_DIR / value

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_allow_origins.split(",") if o.strip()]

    @property
    def merged_model_path(self) -> Path:
        """Where the download script leaves the ready-to-serve model"""
        return self.model_dir / "merged"


@lru_cache
def get_settings() -> Settings:
    return Settings()
