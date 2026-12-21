# llm-ops-lab

로컬 VLM(Ollama)과 외부 모델(Gemini) 앞에 두는 LLM 라우터와, 라우터가 남긴 호출 기록·Ollama 로그·프로세스 상태를
조회하는 관측용 MCP 서버.

> 상태: 구현 중. 라우터(`/api/chat` 중계, 폴백, 서킷 브레이커, trace 기록)와 관측 MCP 서버(도구 5개)가 동작한다.

## 배경

대상 서비스(Team10 산업안전 제보 서비스)는 제보 사진을 로컬 VLM(`qwen3-vl:4b-instruct`, Ollama)에 보내
보고서를 생성한다. 2026-12-11 RAM 7.8GiB 머신에서 llama-server의 프롬프트 캐시가 상한(기본 8GB) 없이 누적되어
커널 OOM killer가 프로세스를 종료했고, 보고서 생성이 연속으로 실패했다.

이 장애에서 다음 문제가 드러났다.

- **장애가 곧바로 사용자 실패가 된다.** 대체 경로가 없고, 응답하지 않는 머신에 연결 재시도로 약 135초씩 대기한다.
- **실패 원인을 구분할 수 없다.** 머신 정지, 프로세스 종료, 생성 중 연결 끊김이 클라이언트에서는 모두
  `ConnectError` 또는 `RemoteProtocolError`로만 보인다.
- **원인 분석에 필요한 근거가 흩어져 있다.** 커널 로그, Ollama 로그, 컨테이너 로그, 메모리 사용량을 각각 수집해
  시각을 맞춰야 했다.

## 목표

- 클라이언트 코드를 바꾸지 않는다. 기존 Ollama 클라이언트는 `OLLAMA_HOST`만 라우터로 바꿔 연결한다.
- 로컬 모델 장애 시 외부 모델로 폴백하되, 이미 전송한 출력에 다른 모델의 출력이 섞이지 않게 한다.
- 모든 호출의 실패 종류·지연·토큰을 기록하고, 프롬프트·이미지·응답 본문은 저장하지 않는다.
- 장애 조사에 필요한 근거(trace, Ollama 로그, 프로세스 메모리)를 에이전트가 MCP로 한 번에 조회할 수 있게 한다.
  원인 판정은 도구가 아닌 에이전트가 한다.

## 구성

```mermaid
flowchart LR
    client["클라이언트<br/>(Team10 백엔드)"]
    agent["에이전트<br/>(Claude Code)"]

    subgraph llmops["llm-ops-lab"]
        router["라우터<br/>llmops :8100"]
        db[("SQLite<br/>trace DB")]
        mcp["관측 MCP 서버<br/>llmops-mcp"]
    end

    ollama["Ollama<br/>(1순위)"]
    gemini["Gemini<br/>(폴백)"]
    log[/"Ollama 로그"/]

    client -- "OLLAMA_HOST<br/>/api/chat" --> router
    router --> ollama
    router -. "첫 조각 전 실패 시" .-> gemini
    router -- "trace 쓰기" --> db

    agent -- "MCP (stdio)" --> mcp
    mcp -- "읽기 전용" --> db
    mcp --> log
    mcp -- "/api/version, /api/ps" --> ollama
    mcp -- "/router/status" --> router
    ollama -. "serve 출력" .-> log
```

| 경로 | 역할 |
|---|---|
| [`src/llmops/router/`](src/llmops/router/README.md) | Ollama 호환 HTTP API, 후보 선택·폴백, 서킷 브레이커, 동시성 제한, provider 구현 |
| [`src/llmops/mcp_server/`](src/llmops/mcp_server/README.md) | 읽기 전용 관측 도구, 메트릭 집계, Ollama 로그 파싱, 장애 근거 묶음 |
| `src/llmops/store.py` | trace 저장소(SQLite). 라우터가 쓰고 MCP 서버가 읽는다 |
| `src/llmops/config.py` | 설정. `LLMOPS_` 접두사 환경변수 또는 `.env` |
| `tests/` | 라우팅·중계·Gemini 변환·MCP 도구 동작 테스트 |

## 실행

```bash
uv sync
mkdir -p ~/.ollama/logs && ollama serve >> ~/.ollama/logs/server.log 2>&1 &
uv run llmops                      # 라우터 :8100 → Ollama :11434, trace는 data/llmops.db
uv run pytest
```

Ollama 로그는 위처럼 파일로 리다이렉트해야 MCP 서버가 읽을 수 있다.

클라이언트는 `OLLAMA_HOST`를 라우터 주소로 바꾼다. Team10 백엔드(Docker)에서는
`OLLAMA_HOST=http://host.docker.internal:8100`이다.

### 설정

| 환경변수 | 기본값 | 설명 |
|---|---|---|
| `LLMOPS_OLLAMA_URL` | `http://127.0.0.1:11434` | 상류 Ollama |
| `LLMOPS_OLLAMA_MAX_CONCURRENCY` | `1` | Ollama 동시 요청 수 |
| `LLMOPS_GEMINI_API_KEY` | 없음 | 설정하면 Gemini를 폴백 후보로 추가한다 |
| `LLMOPS_GEMINI_MODEL` | 없음 | 키를 설정하면 함께 필요하다 |
| `LLMOPS_DB_PATH` | `data/llmops.db` | trace DB |
| `LLMOPS_DEFAULT_SERVICE_ID` | `team10` | `X-Service-Id` 헤더가 없을 때의 서비스 이름 |
| `LLMOPS_OLLAMA_LOG_PATH` | `~/.ollama/logs/server.log` | MCP 서버가 읽는 Ollama 로그 |

전체 목록과 기본값은 `.env.example`에 있다. `cp .env.example .env` 후 필요한 줄의 주석을 푼다.

### 관측 MCP 서버

```bash
claude mcp add llm-ops -- uv run --directory "$PWD" llmops-mcp
```

## 설계 결정

### 저장소는 SQLite

trace를 쓰는 쪽은 라우터 프로세스 하나이고 MCP 서버는 읽기만 한다. WAL 모드라서 읽기와 쓰기가 서로 막지 않는다. 병목은 몇 초씩 걸리는 로컬 VLM 추론이고 insert는 1ms 미만이라 DB가 성능을 좌우하지 않는다. 클라이언트가 연결을 끊는 경로에서도 trace가 남아야 해서 쓰기는 동기로 한다.

라우터 인스턴스가 여러 개가 되거나, 다른 호스트에서 trace를 쓰거나, 여러 서비스의 trace를 한곳에 모아 집계해야 하면 Postgres로 옮긴다. 저장소는 `create_app`에 주입되는 `TraceStore` 하나로 모여 있어서 이 부분만 바꾸면 된다.

라우터와 MCP 서버의 설계 결정은 각 디렉터리의 README에 있다.
