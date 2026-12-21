# llm-ops-lab

로컬 VLM(Ollama)과 외부 모델(Gemini)을 묶는 LLM 라우터와, 호출 트레이스·메트릭·Ollama 로그·백엔드 로그를 조회하는 관측용 MCP 서버.

> 상태: 구현 중. 라우터(`/api/chat` 중계, 폴백, 브레이커, trace 기록)와 관측 MCP 서버(도구 5개)가 동작한다.

## 실행

```bash
uv sync
mkdir -p ~/.ollama/logs && ollama serve >> ~/.ollama/logs/server.log 2>&1 &
uv run llmops                      # 라우터 :8100 → Ollama :11434, trace는 data/llmops.db
uv run pytest
```

Team10 백엔드는 `OLLAMA_HOST=http://host.docker.internal:8100`만 바꿔 붙인다.
설정은 `LLMOPS_` 접두사 환경변수 또는 `.env` (`LLMOPS_OLLAMA_URL`, `LLMOPS_DB_PATH`, `LLMOPS_DEFAULT_SERVICE_ID` 등).
`GET /router/status`는 후보별 브레이커 상태와 사용 중 자리 수를 돌려준다.

## 관측 MCP 서버

```bash
claude mcp add llm-ops -- uv run --directory "$PWD" llmops-mcp
```

stdio로 뜨고 모든 도구가 읽기 전용이다. trace DB(`LLMOPS_DB_PATH`)는 읽기 전용으로 열고, Ollama 로그는
`LLMOPS_OLLAMA_LOG_PATH`(기본 `~/.ollama/logs/server.log`), 라우터 상태는 `LLMOPS_ROUTER_URL`에서 읽는다.

| 도구 | 하는 일 |
|---|---|
| `list_traces` | 최근 호출 목록 (status, provider, service_id 필터) |
| `get_trace` | 한 건의 시도 순서, 실패 분류, 대기·TTFT·전체 시간, 토큰 |
| `llm_metrics` | provider·모델·프롬프트·서비스별 건수, 오류율, 폴백율, p50/p95, 출력 토큰/초, 비용 |
| `ollama_status` | Ollama 버전과 로드된 모델, ollama·llama-server RSS, 라우터 브레이커 상태 |
| `diagnose` | 실패를 시간으로 묶고 묶음마다 근거를 모음 |

`diagnose`는 원인을 판정하지 않고 센 사실만 낸다. 실패 묶음마다 error_class별 건수, provider별 시도 결과,
폴백으로 살린 요청, 브레이커 열림, 대기 초과, 묶음 전후 Ollama 로그(llama-server 재시작 시각, prompt cache
MiB 추이, ERROR/WARN 줄), 직전 정상 요청의 p50 TTFT를 붙인다. llama-server 줄에는 시각이 없어 바로 앞
Ollama 줄의 시각을 이어받는다. 진단 규칙을 코드에 굳히지 않고, 같은 근거를 보고 원인을 정하는 일은 에이전트에게 맡긴다.

## 설계 결정

### 저장소는 SQLite

trace를 쓰는 쪽은 라우터 프로세스 하나이고 MCP 서버는 읽기만 한다. WAL 모드라서 읽기와 쓰기가 서로 막지 않는다. 병목은 몇 초씩 걸리는 로컬 VLM 추론이고 insert는 1ms 미만이라 DB가 성능을 좌우하지 않는다. 클라이언트가 연결을 끊는 경로에서도 trace가 남아야 해서 쓰기는 동기로 한다.

라우터 인스턴스가 여러 개가 되거나, 다른 호스트에서 trace를 쓰거나, 여러 서비스의 trace를 한곳에 모아 집계해야 하면 Postgres로 옮긴다. 저장소는 `create_app`에 주입되는 `TraceStore` 하나로 모여 있어서 이 부분만 바꾸면 된다.
