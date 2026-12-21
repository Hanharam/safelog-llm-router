"""Ollama 서버 로그(`ollama serve` 출력을 리다이렉트한 파일)를 시각이 붙은 줄로 바꾼다.

로그에는 세 가지 줄이 섞인다. Ollama 자신의 `time=2026-12-17T19:01:24.571+09:00 level=INFO ...`,
요청 로그 `[GIN] 2026/12/17 - 18:04:46 | ...`(시간대 없는 로컬 시각), 그리고 시각이 없는
llama-server 출력(`cache state`, `KV buffer` 등)이다. 시각이 없는 줄은 바로 앞에서 시각을 가진 줄의
시각을 이어받는다. 첫 시각 줄 이전의 줄은 시각을 알 수 없어 버린다. Ollama 0.40.17 로그로 확인했다.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

LineKind = Literal["runner_start", "cache_state", "error", "warn", "other"]

_TIME = re.compile(r"^time=(\S+)")
_GIN = re.compile(r"^\[GIN\] (\d{4}/\d{2}/\d{2} - \d{2}:\d{2}:\d{2})")
_LEVEL = re.compile(r"\blevel=(ERROR|WARN)\b")
_CACHE = re.compile(r"cache state: (\d+) prompts, ([\d.]+) MiB")


class LogLine(BaseModel):
    ts: float  # epoch 초
    kind: LineKind
    text: str
    cache_mib: float | None = None  # kind == "cache_state"일 때 prompt cache 크기


class LogRead(BaseModel):
    lines: list[LogLine] = []
    error: str | None = None  # 읽지 못한 이유. 있으면 lines는 비어 있다


def _line_ts(line: str) -> float | None:
    if m := _TIME.match(line):
        try:
            return datetime.fromisoformat(m.group(1)).timestamp()
        except ValueError:
            return None
    if m := _GIN.match(line):
        local = datetime.strptime(m.group(1), "%Y/%m/%d - %H:%M:%S")
        return local.astimezone().timestamp()
    return None


def _kind(line: str) -> tuple[LineKind, float | None]:
    if 'msg="starting llama-server"' in line:
        return "runner_start", None
    if m := _CACHE.search(line):
        return "cache_state", float(m.group(2))
    if m := _LEVEL.search(line):
        return ("error" if m.group(1) == "ERROR" else "warn"), None
    return "other", None


def parse_lines(raw: Iterable[str]) -> list[LogLine]:
    out: list[LogLine] = []
    current: float | None = None
    for text in raw:
        text = text.rstrip("\n")
        if not text.strip():
            continue
        current = _line_ts(text) or current
        if current is None:
            continue
        kind, mib = _kind(text)
        out.append(LogLine(ts=current, kind=kind, text=text, cache_mib=mib))
    return out


def read_log(path: str | Path) -> LogRead:
    p = Path(path).expanduser()
    try:
        with p.open(encoding="utf-8", errors="replace") as f:
            return LogRead(lines=parse_lines(f))
    except OSError as e:
        return LogRead(error=f"cannot read {p}: {e.strerror or e}")
