from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LLMOPS_", env_file=".env", extra="ignore")

    host: str = "127.0.0.1"
    port: int = 8100

    # 상류 Ollama. OLLAMA_HOST는 Ollama 자신이 쓰는 이름이라 겹치지 않게 둔다.
    ollama_url: str = "http://127.0.0.1:11434"
    connect_timeout: float = 3.0
    read_timeout: float = 300.0
    # 8GB 머신에서 모델 고정 사용량이 4.8GB라 동시에 하나만 돌린다.
    ollama_max_concurrency: int = 1
    queue_timeout: float = 60.0
    breaker_failures: int = 3
    breaker_cooldown: float = 30.0

    db_path: str = "data/llmops.db"
    default_service_id: str = "team10"
