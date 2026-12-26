# safelog-llm-router

로컬 VLM(Ollama)과 외부 모델(Gemini, CLOVA Studio) 앞에 두는 LLM 라우터와, 라우터가 남긴 호출 기록·Ollama 로그·프로세스 상태를
조회하는 관측용 MCP 서버.

> 상태: 라우터(`/api/chat` 중계, 폴백, 서킷 브레이커, trace 기록)와 관측 MCP 서버(도구 5개)가 동작하고,
> 부하·장애 주입 측정을 마쳤다.

## 배경

대상 서비스 SafeLog(AI-P Team10의 산업안전 제보 서비스)는 제보 사진을 로컬 VLM(`qwen3-vl:4b-instruct`, Ollama)에 보내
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
    client["클라이언트<br/>(SafeLog 백엔드)"]
    agent["에이전트<br/>(Claude Code)"]

    subgraph llmops["safelog-llm-router"]
        router["라우터<br/>llmops :8100"]
        db[("SQLite<br/>trace DB")]
        mcp["관측 MCP 서버<br/>llmops-mcp"]
    end

    ollama["Ollama<br/>(1순위)"]
    gemini["Gemini<br/>(폴백)"]
    clova["CLOVA Studio<br/>(폴백)"]
    log[/"Ollama 로그"/]

    client -- "OLLAMA_HOST<br/>/api/chat" --> router
    router --> ollama
    router -. "첫 조각 전 실패 시" .-> gemini
    router -. "Gemini도 실패 시" .-> clova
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
| `tests/` | 라우팅·중계·Gemini·CLOVA 변환·MCP 도구 동작 테스트 |

## 실행

```bash
uv sync
mkdir -p ~/.ollama/logs && ollama serve >> ~/.ollama/logs/server.log 2>&1 &
uv run llmops                      # 라우터 :8100 → Ollama :11434, trace는 data/llmops.db
uv run pytest
```

Ollama 로그는 위처럼 파일로 리다이렉트해야 MCP 서버가 읽을 수 있다.

클라이언트는 `OLLAMA_HOST`를 라우터 주소로 바꾼다. SafeLog 백엔드(Docker)에서는
`OLLAMA_HOST=http://host.docker.internal:8100`이다.

### 설정

| 환경변수 | 기본값 | 설명 |
|---|---|---|
| `LLMOPS_OLLAMA_URL` | `http://127.0.0.1:11434` | 상류 Ollama |
| `LLMOPS_OLLAMA_MAX_CONCURRENCY` | `1` | Ollama 동시 요청 수 |
| `LLMOPS_GEMINI_API_KEY` | 없음 | 설정하면 Gemini를 폴백 후보로 추가한다 |
| `LLMOPS_GEMINI_MODEL` | 없음 | 키를 설정하면 함께 필요하다 |
| `LLMOPS_CLOVA_API_KEY` | 없음 | 설정하면 CLOVA Studio를 Gemini 다음 폴백 후보로 추가한다 |
| `LLMOPS_CLOVA_VISION_MODEL` | 없음 | 이미지를 받는 모델(HCX-005). 키를 설정하면 이것과 아래 중 하나 이상 필요하다 |
| `LLMOPS_CLOVA_REASONING_MODEL` | 없음 | JSON 스키마를 받는 추론 모델(HCX-007) |
| `LLMOPS_DB_PATH` | `data/llmops.db` | trace DB |
| `LLMOPS_DEFAULT_SERVICE_ID` | `team10` | `X-Service-Id` 헤더가 없을 때의 서비스 이름 |
| `LLMOPS_OLLAMA_LOG_PATH` | `~/.ollama/logs/server.log` | MCP 서버가 읽는 Ollama 로그 |

전체 목록과 기본값은 `.env.example`에 있다. `cp .env.example .env` 후 필요한 줄의 주석을 푼다.

### 관측 MCP 서버

```bash
claude mcp add llm-ops -- uv run --directory "$PWD" llmops-mcp
```

## 측정

Apple M4·16GB Mac에서 SafeLog 1단계 요청(사진 1장 + JSON 스키마)으로 측정했다. 조건과 원본은
[`docs/benchmark.md`](docs/benchmark.md)에 있다.

- **장애 주입**: 요청을 보내는 중에 `ollama serve`를 SIGKILL로 종료했다. 영향을 받은 11건이 모두 Gemini 폴백으로
  성공했다. 종료 약 2초 뒤 브레이커가 열렸고, 그 뒤 요청은 Ollama에 연결을 시도하지 않고 바로 Gemini로 갔다.
- **동시성**: 클라이언트 동시성을 1에서 4로 올려도 llama-server 최대 RSS는 5.3GB로 그대로였다. 늘어난 부하는
  메모리 대신 라우터 대기 시간(c=4에서 p95 26.9초)으로 나타났다. 측정 머신은 SafeLog 서버(8GB)보다 메모리가
  넉넉해서 OOM이 아니라 RSS가 늘지 않는 것으로 제한의 효과를 확인했다.
- **라우터 오버헤드**: 짧은 요청에서 라우터 경유와 직접 연결의 p50 차이가 약 1ms였고, 측정 잡음과 구분되지 않았다.
- **측정으로 찾은 버그**: 같은 장애 주입을 처음 돌렸을 때는 폴백 18건이 모두 실패했다. 확인한 Gemini Flash 모델이
  `presence_penalty`를 지원하지 않았기 때문이다. 텍스트만 보낸 스모크 테스트에서는 드러나지 않았다.

## 설계 결정

| 결정 | 이유 | 자세히 |
|---|---|---|
| Ollama API 모양을 그대로 받는다 | 클라이언트는 `OLLAMA_HOST`만 바꾸면 된다 | [router](src/llmops/router/README.md#api) |
| 첫 응답 조각 전 실패만 폴백한다 | 다른 모델의 출력이 이어 붙어 JSON이 깨지거나 두 번 과금되지 않게 | [폴백](src/llmops/router/README.md#폴백) |
| 요청이 쓰는 기능(이미지, JSON 스키마)을 지원하는 후보에만 보낸다 | 폴백 대상이 요청을 처리하지 못하면 폴백이 의미 없다. 지원 여부는 설정에서 읽는다 | [능력 기반 후보 선택](src/llmops/router/README.md#능력-기반-후보-선택) |
| 연결 타임아웃 3초와 읽기 타임아웃을 나눈다 | 응답 없는 머신에 SYN 재시도로 약 135초 기다리지 않고, 긴 추론은 끊지 않는다 | [타임아웃](src/llmops/router/README.md#타임아웃) |
| Ollama 동시 요청을 1건으로 제한한다 | 8GB 머신에서 요청을 겹치면 메모리가 부족해진다 | [동시성 제한](src/llmops/router/README.md#동시성-제한) |
| 프롬프트·이미지·응답 본문을 저장하지 않는다 | 현장 사진이 들어 있다. 길이와 지문만으로 진단할 수 있게 trace를 설계했다 | [trace](src/llmops/router/README.md#trace) |
| MCP 도구는 원인을 판정하지 않는다 | 진단 규칙을 코드에 고정하면 규칙에 없는 장애를 놓친다 | [mcp_server](src/llmops/mcp_server/README.md#원인을-판정하지-않는다) |

### LiteLLM과 다르게 판단한 지점

라우터 계층(폴백, 쿨다운, 로깅 필드)은 LiteLLM(커밋 `57d96b4009`)의 코드를 읽고 참고했다. 배포 형태와 요청이
달라서 다르게 정한 지점이 있다.

| 항목 | LiteLLM | safelog-llm-router | 이유 |
|---|---|---|---|
| 연결 오류 | `_is_cooldown_required`가 예외 문자열에 `APIConnectionError`가 있으면 쿨다운하지 않는다 | `connect_refused`, `connect_timeout`을 브레이커 실패로 센다 | 로컬 deployment가 하나뿐이고, OOM으로 프로세스가 죽으면 가장 먼저 연결 거부가 나타난다 |
| 스트림 도중 실패 | `MidStreamFallbackError`가 생성된 내용(`generated_content`)을 다음 모델에 넘겨 이어 쓰게 한다 | 첫 조각 전 실패만 폴백하고, 이후 실패는 스트림 안 `error`로 끝낸다 | 응답이 JSON 스키마를 따라야 하고, 다른 모델이 이어 쓰면 사진을 다시 해석한다 |
| 4xx | 429와 401·402·404·408은 쿨다운하고 나머지 4xx는 하지 않는다 | 429는 브레이커에 센다. 그 밖의 4xx는 `client_error`로 세지 않되, Gemini 키 오류(401·403, `API_KEY_INVALID`)는 우리 설정 문제라 센다 | 요청 잘못과 provider 설정 잘못을 나눈다 |
| 클라이언트 프로토콜 | OpenAI 형식 프록시 | Ollama `/api/chat` | 대상 서비스가 Ollama 클라이언트를 쓴다 |

LiteLLM을 쓰지 않은 이유는 구현 경험과 SafeLog 무수정 연동이 목적이었기 때문이다. 실무라면 필수 기능, 비용 추적,
프로토콜 범위를 기준으로 LiteLLM을 먼저 평가하고, 마이그레이션을 막는 기능이 빠져 있을 때 직접 만드는 쪽을 택한다.

### 저장소는 SQLite

trace를 쓰는 쪽은 라우터 프로세스 하나이고 MCP 서버는 읽기만 한다. WAL 모드라서 읽기와 쓰기가 서로 막지 않는다. 병목은 몇 초씩 걸리는 로컬 VLM 추론이고 insert는 1ms 미만이라 DB가 성능을 좌우하지 않는다. 클라이언트가 연결을 끊는 경로에서도 trace가 남아야 해서 쓰기는 동기로 한다.

라우터 인스턴스가 여러 개가 되거나, 다른 호스트에서 trace를 쓰거나, 여러 서비스의 trace를 한곳에 모아 집계해야 하면 Postgres로 옮긴다. 저장소는 `create_app`에 주입되는 `TraceStore` 하나로 모여 있어서 이 부분만 바꾸면 된다.

라우터와 MCP 서버의 설계 결정은 각 디렉터리의 README에 있다.
