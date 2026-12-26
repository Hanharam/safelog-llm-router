# 측정

2026-12-21, `scripts/bench.py`로 측정. 원본 결과는 `docs/benchmark/*.json`.

## 환경

| 항목 | 값 |
|---|---|
| 머신 | Apple M4 (10코어), 메모리 16GB, macOS 26.6.2 |
| Ollama | 0.40.17 |
| 로컬 모델 | `qwen3-vl:4b-instruct` (digest `84f7ed80…`) |
| 폴백 모델 | `gemini-3.5-flash-lite` (무료 티어) |
| 라우터 설정 | 기본값. Ollama 동시 1건, 대기 한도 60초, 연결 타임아웃 3초, 브레이커 연속 3회·쿨다운 30초 |

### 요청

SafeLog 백엔드의 1단계(사진 묘사) 요청을 백엔드 코드로 그대로 만들었다. 시스템 프롬프트, 1024px로 줄인
시드 사진 1장(Pexels 라이선스), JSON 스키마(`format`), `temperature 0.2`, `num_ctx 8192`, `num_predict 600`,
`presence_penalty 1.5`. 시드 사진 5장을 차례로 돌려 쓴다. 같은 요청을 반복하면 Ollama 프롬프트 캐시가 적중해
실제보다 빨라지기 때문이다.

## 1. 동시성별 지연 (라우터 경유)

동시성 c는 클라이언트가 동시에 진행하는 요청 수다. 각 20건, 모두 Ollama가 처리했고 실패 0건.

| c | TTFT p50 | TTFT p95 | 전체 p50 | 전체 p95 | 라우터 대기 p50 | 라우터 대기 p95 | 출력 토큰/초 p50 | llama-server 최대 RSS |
|---|---|---|---|---|---|---|---|---|
| 1 | 1.3초 | 7.6초 | 5.0초 | 14.0초 | 0초 | 0초 | 27 | 5.29GB |
| 2 | 3.7초 | 7.4초 | 6.8초 | 12.7초 | 3.2초 | 7.0초 | 29 | 5.30GB |
| 4 | 13.9초 | 29.0초 | 17.6초 | 32.9초 | 12.6초 | 26.9초 | 28 | 5.28GB |

- **동시성을 올려도 llama-server 메모리는 늘지 않는다.** 라우터가 Ollama에 한 번에 한 건만 보내므로
  c=4에서도 최대 RSS가 c=1과 같다(5.3GB). 대신 늘어난 부하는 라우터 대기 시간으로 나타난다.
- c=4의 대기 p95(26.9초)는 대기 한도 60초 안이라 Gemini로 넘어간 요청은 없었다. 한 건 처리에 5~14초가
  걸리므로 동시 6~7건을 넘으면 대기 한도에 닿아 Gemini로 넘어가기 시작한다고 추정한다(측정하지 않음).
- 생성 속도는 동시성과 무관하게 약 28 토큰/초다. TTFT는 Ollama 캐시 적중 여부에 따라 0.2~12초로 크게
  흔들려서, 동시성 단계 간 처리량 비교는 의미가 작다.

## 2. 라우터 오버헤드

위 요청은 캐시 때문에 TTFT 편차가 커서 오버헤드를 가려낼 수 없다. 그래서 같은 짧은 텍스트 요청
(`"hi"`, `num_predict 1`)을 50건씩 라우터 경유와 Ollama 직접 연결로 번갈아 보냈다(c=1, 2회 반복).

| | 라우터 p50 | 직접 p50 | 라우터 p95 | 직접 p95 |
|---|---|---|---|---|
| 1회 | 32.3ms | 33.2ms | 38.8ms | 41.7ms |
| 2회 | 36.2ms | 37.4ms | 50.3ms | 42.4ms |

p50 차이는 약 1ms이고 방향도 일정하지 않아 측정 잡음과 구분되지 않는다. 트레이스 기록(SQLite 동기 쓰기)을
포함한 라우터 비용은 로컬 VLM 추론 시간(초 단위)에 비해 무시할 수 있다.

## 3. 장애 주입

별도로 띄운 `ollama serve`(:11500) 앞에 라우터를 두고, 동시성 2로 요청을 보내다 25초에 `ollama serve`와
자식 프로세스(llama-server)를 SIGKILL로 종료했다. 커널 OOM killer와 같은 신호다.

### 결과 (penalty 옵션 수정 후)

| 항목 | 값 |
|---|---|
| 종료 영향을 받은 요청 (종료 시점에 진행 중이거나 이후 시작) | 11건 |
| 그중 성공 | **11건 (100%)**, 모두 Gemini가 처리 |
| 종료 시점에 진행 중이던 요청 | 2건, 둘 다 폴백으로 성공 |
| 브레이커가 열리기까지 Ollama에 시도해 실패한 요청 | 3건 (`server_disconnect` 1, `connect_refused` 2) |
| 종료부터 브레이커 열림까지 | 약 2초 (세 번째 실패 시점) |
| Ollama 실패 감지 시간 (`connect_refused`) | 2ms |
| Gemini 첫 토큰까지 (폴백 후) | p50 4.3초, p95 9.1초 |

종료 시점에 진행 중이던 2건 중 하나는 Ollama가 아직 첫 토큰 전(프롬프트 처리 중)이라 `server_disconnect` 후
Gemini로 넘어갔고, 다른 하나는 라우터 대기열에 있다가 차례가 왔을 때 `connect_refused`로 넘어갔다.
첫 토큰을 보낸 뒤에 끊겼다면 출력이 섞이지 않도록 스트림 안 `error`로 끝난다(라우터 설계). 브레이커가 열린
뒤에는 Ollama에 연결을 시도하지 않고 바로 Gemini로 보낸다(`breaker_open`, 0ms).

### 수정 전에 발견한 문제

같은 측정을 처음 돌렸을 때는 종료 영향을 받은 18건이 **모두 실패**했다. Gemini가 매번 HTTP 400
`Penalty is not enabled for this model`을 돌려줬다. SafeLog 1단계 요청의 `presence_penalty`를 라우터가
Gemini `presencePenalty`로 옮겼는데, 확인한 Flash 모델은 penalty를 지원하지 않는다. 텍스트만 보낸 스모크
테스트에서는 드러나지 않았고, 실제 서비스 요청으로 장애를 주입해서 찾았다. 모델 능력 설정
`LLMOPS_GEMINI_PENALTY`(기본 false)를 추가해 고쳤다. 원본은 `docs/benchmark/failover_before_fix.json`.

### 무료 티어 한도

`gemini-3.5-flash-lite` 무료 티어는 분당 15건이다. 수정 전 측정에서 4초 안에 18건이 Gemini로 가서(400으로 끝난 요청도 한도에 들어간 것으로 보인다)
직후 호출이 429를 받았다. 브레이커가 열리면 모든 요청이 Gemini로 가므로, 실제 운영에서는 Gemini 쪽에도 동시성 제한이나
유료 티어가 필요하다.

## 재현

```bash
# 요청 본문 디렉터리: Ollama /api/chat JSON 파일들 (위 "요청" 참고)
uv run python scripts/bench.py load --payloads <dir> --concurrency 1 2 4 -n 20 \
  --db data/llmops.db --out load_router.json
uv run python scripts/bench.py load --url http://127.0.0.1:11434 --payloads <dir> \
  --concurrency 1 -n 20 --out load_direct.json

# 장애 주입: 종료해도 되는 별도 Ollama와 라우터를 띄운다
OLLAMA_HOST=127.0.0.1:11500 ollama serve &
LLMOPS_PORT=8102 LLMOPS_OLLAMA_URL=http://127.0.0.1:11500 LLMOPS_DB_PATH=data/failover.db uv run llmops &
uv run python scripts/bench.py failover --url http://127.0.0.1:8102 --payloads <dir> \
  --concurrency 2 -n 14 --db data/failover.db --kill-pid <11500의 ollama serve PID> \
  --kill-after 25 --out failover.json
```
