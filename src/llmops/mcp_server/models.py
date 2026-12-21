"""MCP 도구가 주고받는 모양. 도구 결과는 모두 여기 모델로 나가 structured_content가 된다.

trace는 SQLite 행을 TraceRecord로 검증해 들인다. 시각은 epoch 초(`created_at`)와 함께 로컬 시간대
ISO 문자열을 붙인다. Ollama 로그가 로컬 시각이라 에이전트가 둘을 바로 맞춰 볼 수 있게 하기 위해서다.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict


def iso(ts: float) -> str:
    return datetime.fromtimestamp(ts).astimezone().isoformat(timespec="milliseconds")


class AttemptRecord(BaseModel):
    provider: str
    result: str
    ms: float


class TraceRecord(BaseModel):
    model_config = ConfigDict(extra="ignore")

    trace_id: str
    request_id: str | None = None
    created_at: float
    service_id: str | None = None
    endpoint: str | None = None
    requested_model: str | None = None
    served_provider: str | None = None
    served_model: str | None = None
    model_digest: str | None = None
    prompt_hash: str | None = None
    message_count: int | None = None
    image_count: int | None = None
    image_bytes: int | None = None
    uses_json_schema: bool | None = None
    stream: bool | None = None
    num_ctx: int | None = None
    num_predict: int | None = None
    status: str | None = None
    error_class: str | None = None
    error_detail: str | None = None
    fallback_from: str | None = None
    attempts: list[AttemptRecord] = []
    queue_ms: float | None = None
    ttft_ms: float | None = None
    total_ms: float | None = None
    prompt_tokens: int | None = None
    cached_prompt_tokens: int | None = None
    output_tokens: int | None = None
    done_reason: str | None = None
    ollama_load_ms: float | None = None
    ollama_prompt_eval_ms: float | None = None
    ollama_eval_ms: float | None = None
    cost_usd: float | None = None

    @property
    def time(self) -> str:
        return iso(self.created_at)


class TraceSummary(BaseModel):
    trace_id: str
    time: str
    service_id: str | None
    requested_model: str | None
    served_provider: str | None
    status: str | None
    error_class: str | None
    fallback_from: str | None
    ttft_ms: float | None
    total_ms: float | None
    output_tokens: int | None

    @classmethod
    def of(cls, t: TraceRecord) -> TraceSummary:
        return cls(time=t.time, **t.model_dump(include=set(cls.model_fields) - {"time"}))
