from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    demo_mode: bool = True
    database_url: str = "sqlite:///./ruraldr.db"
    frontend_origin: str = "http://localhost:5173"
    max_upload_mb: int = 10
    model_dir: Path = Path("./models")

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
