"""trace 목록을 묶음별 집계로 바꾼다. llm_metrics 도구가 쓴다.

오류율은 status=error만 센다. 클라이언트가 끊은 요청(client_cancelled)은 provider 실패가 아니라서
따로 센다. 폴백율은 끝까지 간 요청 가운데 폴백한 비율이다. 분위수는 nearest-rank로 구한다.
출력 토큰/초는 생성 구간(total - ttft)의 합으로 출력 토큰 합을 나눈 값이다.
응답한 provider가 없는 실패 요청은 처음 실제로 시도한 provider로, 모델은 요청한 모델로 묶는다.
그래야 provider가 죽어 있던 구간의 실패가 그 provider의 오류율에 잡힌다.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Literal

from pydantic import BaseModel

from .models import TraceRecord

GroupBy = Literal["provider", "model", "prompt_hash", "service_id"]


def _key(t: TraceRecord, group_by: GroupBy) -> str | None:
    match group_by:
        case "provider":
            tried = [a.provider for a in t.attempts if a.result != "unsupported"]
            return t.served_provider or (tried[0] if tried else None)
        case "model":
            return t.served_model or t.requested_model
        case "prompt_hash":
            return t.prompt_hash
        case "service_id":
            return t.service_id


class GroupMetrics(BaseModel):
    key: str | None
    count: int
    ok: int
    errors: int
    client_cancelled: int
    error_rate: float
    fallback_rate: float
    p50_total_ms: float | None
    p95_total_ms: float | None
    p50_ttft_ms: float | None
    p95_ttft_ms: float | None
    output_tokens_per_s: float | None
    prompt_tokens: int
    cached_prompt_tokens: int
    output_tokens: int
    cost_usd: float


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    return s[max(0, math.ceil(p / 100 * len(s)) - 1)]


def _group(key: str | None, ts: list[TraceRecord]) -> GroupMetrics:
    ok = [t for t in ts if t.status == "ok"]
    errors = sum(t.status == "error" for t in ts)
    finished = len(ok) + errors
    totals = [t.total_ms for t in ok if t.total_ms is not None]
    ttfts = [t.ttft_ms for t in ok if t.ttft_ms is not None]
    gen = [
        (t.output_tokens, t.total_ms - t.ttft_ms)
        for t in ok
        if t.output_tokens is not None and t.total_ms is not None and t.ttft_ms is not None
    ]
    gen_ms = sum(ms for _, ms in gen)
    return GroupMetrics(
        key=key,
        count=len(ts),
        ok=len(ok),
        errors=errors,
        client_cancelled=sum(t.status == "client_cancelled" for t in ts),
        error_rate=errors / finished if finished else 0.0,
        fallback_rate=sum(t.fallback_from is not None for t in ok) / finished if finished else 0.0,
        p50_total_ms=percentile(totals, 50),
        p95_total_ms=percentile(totals, 95),
        p50_ttft_ms=percentile(ttfts, 50),
        p95_ttft_ms=percentile(ttfts, 95),
        output_tokens_per_s=sum(n for n, _ in gen) / gen_ms * 1000 if gen_ms > 0 else None,
        prompt_tokens=sum(t.prompt_tokens or 0 for t in ts),
        cached_prompt_tokens=sum(t.cached_prompt_tokens or 0 for t in ts),
        output_tokens=sum(t.output_tokens or 0 for t in ts),
        cost_usd=sum(t.cost_usd or 0.0 for t in ts),
    )


def aggregate(traces: list[TraceRecord], group_by: GroupBy) -> list[GroupMetrics]:
    groups: dict[str | None, list[TraceRecord]] = defaultdict(list)
    for t in traces:
        groups[_key(t, group_by)].append(t)
    return sorted((_group(k, ts) for k, ts in groups.items()), key=lambda g: g.count, reverse=True)
