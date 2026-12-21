"""SQLite 메타데이터 저장소. 라우터가 쓰고 MCP 서버가 읽는다.

본문(프롬프트 글, 이미지, 응답)은 저장하지 않는다. 길이와 지문만.
"""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS traces (
    trace_id            TEXT PRIMARY KEY,
    request_id          TEXT,
    created_at          REAL NOT NULL,
    service_id          TEXT,
    endpoint            TEXT,
    requested_model     TEXT,
    served_provider     TEXT,
    served_model        TEXT,
    model_digest        TEXT,
    prompt_hash         TEXT,
    message_count       INTEGER,
    image_count         INTEGER,
    image_bytes         INTEGER,
    uses_json_schema    INTEGER,
    stream              INTEGER,
    num_ctx             INTEGER,
    num_predict         INTEGER,
    status              TEXT,
    error_class         TEXT,
    error_detail        TEXT,
    fallback_from       TEXT,
    attempts_json       TEXT,
    queue_ms            REAL,
    ttft_ms             REAL,
    total_ms            REAL,
    prompt_tokens       INTEGER,
    cached_prompt_tokens INTEGER,
    output_tokens       INTEGER,
    done_reason         TEXT,
    ollama_load_ms      REAL,
    ollama_prompt_eval_ms REAL,
    ollama_eval_ms      REAL,
    cost_usd            REAL
);
CREATE INDEX IF NOT EXISTS idx_traces_created ON traces(created_at);
"""


@dataclass
class Trace:
    trace_id: str
    request_id: str | None = None  # 클라이언트가 보낸 X-Request-ID. 겹칠 수 있어 키로 쓰지 않는다
    created_at: float = field(default_factory=time.time)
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
    status: str | None = None  # ok / error / client_cancelled
    error_class: str | None = None
    error_detail: str | None = None
    fallback_from: str | None = None
    attempts: list[dict[str, Any]] = field(default_factory=list)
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

    def to_row(self) -> dict[str, Any]:
        row = asdict(self)
        row["attempts_json"] = json.dumps(row.pop("attempts"), ensure_ascii=False)
        for k in ("uses_json_schema", "stream"):
            if row[k] is not None:
                row[k] = int(row[k])
        return row


class TraceStore:
    def __init__(self, path: str | Path, readonly: bool = False):
        self.path = str(path)
        if readonly:
            # MCP 서버용. 파일이 없으면 만들지 않고 sqlite3.OperationalError를 낸다.
            uri = f"{Path(self.path).absolute().as_uri()}?mode=ro"
            self._conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            return
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        # 쓰기는 한 프로세스(라우터)뿐이고 건당 1ms 미만이라 연결 하나를 공유한다.
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")  # MCP 서버가 동시에 읽을 수 있게
        self._conn.executescript(SCHEMA)

    def insert_trace(self, trace: Trace) -> None:
        row = trace.to_row()
        cols = ", ".join(row)
        params = ", ".join(f":{c}" for c in row)
        self._conn.execute(f"INSERT INTO traces ({cols}) VALUES ({params})", row)

    def get_trace(self, trace_id: str) -> dict[str, Any] | None:
        cur = self._conn.execute("SELECT * FROM traces WHERE trace_id = ?", (trace_id,))
        r = cur.fetchone()
        return _decode(r) if r else None

    def list_traces(
        self,
        limit: int | None = 50,
        since: float | None = None,
        until: float | None = None,
        status: str | None = None,
        provider: str | None = None,
        service_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """최근 것부터. 조건은 모두 AND, provider는 실제로 응답한 provider(served_provider)."""
        filters = {
            "created_at >= ?": since,
            "created_at < ?": until,
            "status = ?": status,
            "served_provider = ?": provider,
            "service_id = ?": service_id,
        }
        used = [(cond, v) for cond, v in filters.items() if v is not None]
        where = " AND ".join(cond for cond, _ in used) or "1"
        params: list[Any] = [v for _, v in used]
        sql = f"SELECT * FROM traces WHERE {where} ORDER BY created_at DESC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        return [_decode(r) for r in self._conn.execute(sql, params).fetchall()]

    def close(self) -> None:
        self._conn.close()


def _decode(r: sqlite3.Row) -> dict[str, Any]:
    d = dict(r)
    d["attempts"] = json.loads(d.pop("attempts_json") or "[]")
    return d
