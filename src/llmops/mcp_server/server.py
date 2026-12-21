"""관측 MCP 서버. 라우터가 남긴 trace, Ollama 상태와 로그를 읽기 전용 도구로 연다.

stdio로 띄워 Claude Code 같은 에이전트가 붙는다. trace DB는 도구를 부를 때마다 읽기 전용으로 열어서,
라우터가 아직 DB를 만들지 않았을 때 서버가 먼저 떠도 되고 쓰기는 절대 하지 않는다. 외부 응답
(Ollama API, 라우터 /router/status)은 경계에서 Pydantic으로 검증하고, 닿지 않는 소스는 예외 대신
그 사실을 결과 필드에 남긴다. 원인 판정은 하지 않고 사실만 돌려준다.
"""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Literal, TypeVar

import httpx
import psutil
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, ConfigDict, ValidationError

from ..config import Settings
from ..store import TraceStore
from .diagnose import Diagnosis, diagnose
from .metrics import GroupBy, GroupMetrics, aggregate
from .models import TraceRecord, TraceSummary, iso
from .ollama_log import read_log

READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)
_PROCESS_NAMES = ("ollama", "llama-server")

M = TypeVar("M", bound=BaseModel)


class _Version(BaseModel):
    version: str


class LoadedModel(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str
    size: int | None = None
    size_vram: int | None = None
    context_length: int | None = None
    expires_at: str | None = None


class _Ps(BaseModel):
    models: list[LoadedModel]


class RouteStatus(BaseModel):
    provider: str
    model: str | None
    breaker: Literal["closed", "open", "half_open"]
    in_use: int
    max_concurrency: int | None


class _RouterStatus(BaseModel):
    routes: list[RouteStatus]


class ProcessRss(BaseModel):
    pid: int
    name: str
    rss_mb: float


class OllamaStatus(BaseModel):
    version: str | None
    loaded_models: list[LoadedModel] | None
    processes: list[ProcessRss]
    routes: list[RouteStatus] | None
    errors: dict[str, str]  # 소스 → 읽지 못한 이유 (ollama, router)


class TraceList(BaseModel):
    traces: list[TraceSummary]


class Metrics(BaseModel):
    since: str
    group_by: GroupBy
    groups: list[GroupMetrics]


def _processes() -> list[ProcessRss]:
    out = []
    for p in psutil.process_iter(["pid", "name", "memory_info"]):
        name = p.info["name"] or ""
        if p.info["memory_info"] is not None and any(n in name for n in _PROCESS_NAMES):
            out.append(
                ProcessRss(pid=p.info["pid"], name=name, rss_mb=p.info["memory_info"].rss / 2**20)
            )
    return out


def create_server(
    settings: Settings | None = None,
    http: httpx.AsyncClient | None = None,
    clock: Callable[[], float] = time.time,
) -> MCPServer:
    settings = settings or Settings()
    http = http or httpx.AsyncClient(timeout=httpx.Timeout(5.0, connect=settings.connect_timeout))
    mcp = MCPServer("llm-ops")

    @contextmanager
    def traces_db() -> Iterator[TraceStore]:
        try:
            store = TraceStore(settings.db_path, readonly=True)
        except sqlite3.OperationalError as e:
            raise ToolError(f"trace DB {settings.db_path} not readable: {e}") from e
        try:
            yield store
        finally:
            store.close()

    def load(since: float, until: float | None = None, **filters) -> list[TraceRecord]:
        with traces_db() as store:
            rows = store.list_traces(limit=None, since=since, until=until, **filters)
        return [TraceRecord.model_validate(r) for r in rows]

    async def get_json(url: str, model: type[M]) -> M:
        resp = await http.get(url)
        resp.raise_for_status()
        return model.model_validate(resp.json())

    @mcp.tool(annotations=READ_ONLY)
    def list_traces(
        since_minutes: float = 60,
        status: Literal["ok", "error", "client_cancelled"] | None = None,
        provider: str | None = None,
        service_id: str | None = None,
        limit: int = 50,
    ) -> TraceList:
        """최근 LLM 호출 trace를 최신순으로 요약해 나열한다.

        특정 요청이나 실패·폴백된 요청의 trace_id를 찾을 때 먼저 쓴다. 한 건의 시도 순서와 시간
        분해는 get_trace로, 구간 전체의 추세는 llm_metrics로 본다. provider는 처음 시도한 provider가
        아니라 실제로 응답한 provider다. since_minutes 안에서 최대 limit건만 돌려준다.
        """
        with traces_db() as store:
            rows = store.list_traces(
                limit=limit,
                since=clock() - since_minutes * 60,
                status=status,
                provider=provider,
                service_id=service_id,
            )
        return TraceList(traces=[TraceSummary.of(TraceRecord.model_validate(r)) for r in rows])

    @mcp.tool(annotations=READ_ONLY)
    def get_trace(trace_id: str) -> TraceRecord:
        """trace 한 건의 전체 기록을 돌려준다.

        provider 시도 순서(attempts)와 각 시도의 실패 분류, 대기·TTFT·전체 시간, 토큰이 들어 있다.
        한 요청이 왜 느렸는지, 왜 폴백됐는지 볼 때 쓴다. trace_id는 list_traces에서 얻는다.
        없는 trace_id면 오류를 낸다.
        """
        with traces_db() as store:
            row = store.get_trace(trace_id)
        if row is None:
            raise ToolError(f"no trace {trace_id}")
        return TraceRecord.model_validate(row)

    @mcp.tool(annotations=READ_ONLY)
    def llm_metrics(since_minutes: float = 60, group_by: GroupBy = "provider") -> Metrics:
        """최근 since_minutes 구간의 호출을 group_by 기준으로 묶어 집계한다.

        묶음별 건수, 오류율, 폴백율, p50/p95 total·TTFT, 출력 토큰/초, 토큰 합, 비용을 준다.
        개별 요청이 아니라 추세(느려졌는지, 오류가 늘었는지, provider끼리 어떻게 다른지)를 볼 때
        쓴다. 실패가 언제 몰렸고 그때 무슨 일이 있었는지는 diagnose로 본다.
        """
        since = clock() - since_minutes * 60
        return Metrics(since=iso(since), group_by=group_by, groups=aggregate(load(since), group_by))

    @mcp.tool(annotations=READ_ONLY)
    async def ollama_status() -> OllamaStatus:
        """지금 이 순간의 Ollama와 라우터 상태를 돌려준다.

        Ollama 버전과 로드된 모델, ollama·llama-server 프로세스 RSS, 라우터의 후보별 브레이커 상태와
        사용 중인 동시성 자리가 들어 있다. Ollama가 살아 있는지, 모델이 메모리에 올라 있는지,
        브레이커가 열려 있는지 확인할 때 쓴다. 과거 기록은 없으니 지난 문제는 diagnose나 trace
        도구로 본다. 닿지 않는 소스는 해당 필드가 null이고 이유가 errors에 남는다.
        """
        errors: dict[str, str] = {}
        version = loaded = routes = None
        base = settings.ollama_url.rstrip("/")
        try:
            version = (await get_json(f"{base}/api/version", _Version)).version
            loaded = (await get_json(f"{base}/api/ps", _Ps)).models
        except (httpx.HTTPError, ValidationError, ValueError) as e:
            errors["ollama"] = f"{type(e).__name__}: {e}"
        try:
            status = await get_json(
                f"{settings.router_url.rstrip('/')}/router/status", _RouterStatus
            )
            routes = status.routes
        except (httpx.HTTPError, ValidationError, ValueError) as e:
            errors["router"] = f"{type(e).__name__}: {e}"
        return OllamaStatus(
            version=version,
            loaded_models=loaded,
            processes=_processes(),
            routes=routes,
            errors=errors,
        )

    @mcp.tool(name="diagnose", annotations=READ_ONLY)
    def diagnose_tool(since_minutes: float = 60, window_seconds: float = 60) -> Diagnosis:
        """실패 trace를 window_seconds 간격으로 묶고, 묶음마다 원인 조사용 근거를 모은다.

        오류나 폴백이 늘었을 때, 그 시각에 무슨 일이 있었는지 조사하려고 쓴다. 한 요청만 볼 때는
        get_trace, 지표 추세만 볼 때는 llm_metrics가 낫다.

        묶음별: error_class 건수, provider별 시도 결과, 폴백으로 살린 요청 수, 브레이커 열림, 대기 초과,
        묶음 전후 window_seconds 안의 Ollama 로그(llama-server 재시작 시각, prompt cache MiB 추이,
        ERROR/WARN 줄), 직전 window_seconds 정상 요청의 p50 TTFT. 원인은 판정하지 않는다.
        """
        until = clock()
        since = until - since_minutes * 60
        traces = load(since - window_seconds)
        return diagnose(traces, read_log(settings.ollama_log_path), since, until, window_seconds)

    return mcp


def main() -> None:
    create_server().run()
