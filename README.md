# llm-ops-lab

로컬 VLM(Ollama)과 외부 모델(Gemini)을 묶는 LLM 라우터와, 호출 트레이스·메트릭·Ollama 로그·백엔드 로그를 조회하는 관측용 MCP 서버.

> 상태: 구현 중. 현재는 `/api/chat` 중계와 trace 기록까지 동작한다.

## 실행 (현재 구현: `/api/chat` 중계 + trace 기록)

```bash
uv sync
mkdir -p ~/.ollama/logs && ollama serve >> ~/.ollama/logs/server.log 2>&1 &
uv run llmops                      # 라우터 :8100 → Ollama :11434, trace는 data/llmops.db
uv run pytest
```

Team10 백엔드는 `OLLAMA_HOST=http://host.docker.internal:8100`만 바꿔 붙인다.
설정은 `LLMOPS_` 접두사 환경변수 또는 `.env` (`LLMOPS_OLLAMA_URL`, `LLMOPS_DB_PATH`, `LLMOPS_DEFAULT_SERVICE_ID` 등).

## 설계 결정

### 저장소는 SQLite

trace를 쓰는 쪽은 라우터 프로세스 하나이고 MCP 서버는 읽기만 한다. WAL 모드라서 읽기와 쓰기가 서로 막지 않는다. 병목은 몇 초씩 걸리는 로컬 VLM 추론이고 insert는 1ms 미만이라 DB가 성능을 좌우하지 않는다. 클라이언트가 연결을 끊는 경로에서도 trace가 남아야 해서 쓰기는 동기로 한다.

라우터 인스턴스가 여러 개가 되거나, 다른 호스트에서 trace를 쓰거나, 여러 서비스의 trace를 한곳에 모아 집계해야 하면 Postgres로 옮긴다. 저장소는 `create_app`에 주입되는 `TraceStore` 하나로 모여 있어서 이 부분만 바꾸면 된다.
