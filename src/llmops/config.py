from pydantic import SecretStr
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

    # 폴백 Gemini. 키가 없으면 Gemini 후보를 만들지 않는다. 키를 주면 모델도 같이 준다.
    gemini_api_key: SecretStr | None = None
    gemini_model: str | None = None
    # 모델 능력. 처리하지 못하는 기능을 쓰는 요청은 이 후보로 보내지 않는다.
    gemini_vision: bool = True
    gemini_json_schema: bool = True
    # presence·frequency penalty. 확인한 Flash 모델은 지원하지 않고 요청 전체를 400으로 거절해서 기본은 끈다.
    gemini_penalty: bool = False

    # 폴백 CLOVA Studio. 키를 주면 아래 모델 중 하나 이상도 준다. 모델마다 받는 입력이 달라 후보를 따로 둔다.
    clova_api_key: SecretStr | None = None
    # 이미지를 받고 JSON 스키마는 받지 않는 모델 (HCX-005)
    clova_vision_model: str | None = None
    # JSON 스키마를 받고 이미지는 받지 않는 추론 모델 (HCX-007)
    clova_reasoning_model: str | None = None

    db_path: str = "data/llmops.db"
    # MCP 서버가 읽는 곳. 로그는 `ollama serve >> 이 경로 2>&1`로 띄워야 남는다.
    ollama_log_path: str = "~/.ollama/logs/server.log"
    router_url: str = "http://127.0.0.1:8100"
    default_service_id: str = "team10"
