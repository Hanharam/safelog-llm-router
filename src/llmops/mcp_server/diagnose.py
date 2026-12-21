"""실패 trace를 시간으로 묶고, 묶음마다 그 구간의 trace·Ollama 로그에서 센 사실을 붙인다.

입력은 trace 목록과 파싱한 로그 줄이고 I/O는 하지 않는다. 실패(`status != ok`)끼리 간격이 window 이내면
한 묶음(incident)이다. 묶음마다 결과별 시도 수, 폴백으로 살린 요청, 브레이커 열림, 대기 포화, 구간 전후
window 안의 로그 신호(runner 재시작, prompt cache 크기, ERROR/WARN 줄), 직전 정상 구간 기준선을 낸다.
원인 판정은 하지 않는다. 같은 사실을 보고 원인을 정하는 일은 도구를 부르는 에이전트에게 남긴다.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from statistics import median

from pydantic import BaseModel

from .models import TraceRecord, TraceSummary, iso
from .ollama_log import LogLine, LogRead

MAX_LOG_LINES = 20
MAX_SAMPLE_TRACES = 5


class BreakerOpen(BaseModel):
    count: int
    first: str
    last: str


class QueuePressure(BaseModel):
    queue_timeouts: int
    max_queue_ms: float | None


class CacheState(BaseModel):
    first_mib: float
    last_mib: float
    max_mib: float
    samples: int


class LogEvidence(BaseModel):
    window_start: str
    window_end: str
    runner_starts: list[str]  # 각 llama-server 시작 시각
    cache_state: CacheState | None
    errors_and_warnings: list[str]  # 원문, 최대 MAX_LOG_LINES줄
    errors_and_warnings_total: int


class Baseline(BaseModel):
    window_start: str
    ok_count: int
    p50_ttft_ms: float | None


class Incident(BaseModel):
    start: str
    end: str
    failed: int
    client_cancelled: int
    error_classes: dict[str, int]  # status=error인 trace의 최종 error_class
    attempts: dict[str, dict[str, int]]  # provider → 시도 결과 → 건수 (구간 안 모든 trace)
    rescued_by_fallback: int  # 구간 안에서 fallback_from이 있고 ok로 끝난 trace
    breaker_open: BreakerOpen | None
    queue: QueuePressure
    log: LogEvidence | None
    baseline: Baseline
    sample_failures: list[TraceSummary]


class Diagnosis(BaseModel):
    since: str
    until: str
    traces: int
    failed: int
    incidents: list[Incident]
    log_error: str | None  # Ollama 로그를 못 읽었으면 그 이유


def group_failures(failures: list[TraceRecord], window: float) -> list[list[TraceRecord]]:
    groups: list[list[TraceRecord]] = []
    for t in sorted(failures, key=lambda t: t.created_at):
        if groups and t.created_at - groups[-1][-1].created_at <= window:
            groups[-1].append(t)
        else:
            groups.append([t])
    return groups


def _log_evidence(lines: list[LogLine], start: float, end: float) -> LogEvidence:
    inside = [x for x in lines if start <= x.ts <= end]
    cache = [x.cache_mib for x in inside if x.kind == "cache_state" and x.cache_mib is not None]
    problems = [x.text for x in inside if x.kind in ("error", "warn")]
    return LogEvidence(
        window_start=iso(start),
        window_end=iso(end),
        runner_starts=[iso(x.ts) for x in inside if x.kind == "runner_start"],
        cache_state=(
            CacheState(
                first_mib=cache[0], last_mib=cache[-1], max_mib=max(cache), samples=len(cache)
            )
            if cache
            else None
        ),
        errors_and_warnings=problems[:MAX_LOG_LINES],
        errors_and_warnings_total=len(problems),
    )


def _incident(
    group: list[TraceRecord],
    traces: list[TraceRecord],
    log: LogRead,
    window: float,
) -> Incident:
    start, end = group[0].created_at, group[-1].created_at
    span = [t for t in traces if start <= t.created_at <= end]

    attempts: dict[str, Counter[str]] = defaultdict(Counter)
    breaker_times: list[float] = []
    for t in span:
        for a in t.attempts:
            attempts[a.provider][a.result] += 1
            if a.result == "breaker_open":
                breaker_times.append(t.created_at)

    before_start = start - window
    before = [t for t in traces if before_start <= t.created_at < start and t.status == "ok"]
    ttfts = [t.ttft_ms for t in before if t.ttft_ms is not None]
    queue = [t.queue_ms for t in span if t.queue_ms is not None]

    return Incident(
        start=iso(start),
        end=iso(end),
        failed=len(group),
        client_cancelled=sum(t.status == "client_cancelled" for t in group),
        error_classes=dict(
            Counter(t.error_class or "unknown" for t in group if t.status == "error")
        ),
        attempts={p: dict(c) for p, c in attempts.items()},
        rescued_by_fallback=sum(t.status == "ok" and t.fallback_from is not None for t in span),
        breaker_open=(
            BreakerOpen(
                count=len(breaker_times), first=iso(breaker_times[0]), last=iso(breaker_times[-1])
            )
            if breaker_times
            else None
        ),
        queue=QueuePressure(
            queue_timeouts=sum(c["queue_timeout"] for c in attempts.values()),
            max_queue_ms=max(queue) if queue else None,
        ),
        log=None if log.error else _log_evidence(log.lines, start - window, end + window),
        baseline=Baseline(
            window_start=iso(before_start),
            ok_count=len(before),
            p50_ttft_ms=median(ttfts) if ttfts else None,
        ),
        sample_failures=[TraceSummary.of(t) for t in group[:MAX_SAMPLE_TRACES]],
    )


def diagnose(
    traces: list[TraceRecord], log: LogRead, since: float, until: float, window: float
) -> Diagnosis:
    """traces는 [since - window, until] 구간을 넘겨야 첫 묶음의 기준선이 채워진다."""
    traces = sorted(traces, key=lambda t: t.created_at)
    in_range = [t for t in traces if since <= t.created_at <= until]
    failures = [t for t in in_range if t.status != "ok"]
    return Diagnosis(
        since=iso(since),
        until=iso(until),
        traces=len(in_range),
        failed=len(failures),
        incidents=[_incident(g, traces, log, window) for g in group_failures(failures, window)],
        log_error=log.error,
    )
