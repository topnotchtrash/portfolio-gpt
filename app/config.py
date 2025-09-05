from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    PORT: int = 8000
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")
    EMB_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    KB_DIR: str = "./data/kb"
    INDICES_DIR: str = "./indices"
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")
settings = Settings()
