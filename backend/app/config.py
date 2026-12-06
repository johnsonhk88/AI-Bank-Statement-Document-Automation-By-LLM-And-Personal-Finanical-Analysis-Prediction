from pathlib import Path

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    APP_ENV: str = "dev"
    POSTGRES_USER: str = "bankai"
    POSTGRES_PASSWORD: str = ""
    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: str = "5432"
    POSTGRES_DB: str = "bankai"

    @property
    def POSTGRES_URL(self) -> str:
        return (
            f"postgresql+asyncpg://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}"
            f"@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )

    REDIS_URL: str = "redis://localhost:6379/0"
    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_API_KEY: str = ""
    JWT_SECRET: str = ""
    JWT_ALG: str = "HS256"
    JWT_TTL_MINUTES: int = 480
    ADMIN_EMAIL: str = ""
    ADMIN_PASSWORD: str = ""
    ADMIN_PASSWORD_HASH: str = ""
    EMBEDDING_MODEL: str = "intfloat/multilingual-e5-small"
    EMBEDDING_DEVICE: str = "cpu"
    GRAFANA_URL: str = "http://localhost:3001"
    UPLOAD_ROOT: Path = Path(__file__).resolve().parent.parent.parent.parent / "data" / "uploads"
    MAX_UPLOAD_BYTES: int = 50 * 1024 * 1024

    STORAGE_BACKEND: str = "local"
    S3_ENDPOINT: str = ""
    S3_ACCESS_KEY: str = ""
    S3_SECRET_KEY: str = ""
    S3_BUCKET: str = "bankai-statements"
    S3_REGION: str = "us-east-1"
    S3_PATH_STYLE: bool = True

    YOLO_WEIGHTS: str = ""
    ENABLE_OCR: bool = True

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}


settings = Settings()
