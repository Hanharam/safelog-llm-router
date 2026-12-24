# router

Ollama API와 같은 모양의 HTTP 서버. 요청마다 처리할 provider를 정해 중계하고, 결과를 trace로 남긴다.

## 파일

| 파일 | 역할 |
|---|---|
| `app.py` | FastAPI 앱. `/api/chat` 중계, Ollama NDJSON 응답 변환, trace 기록, 설정에서 후보 구성 |
| `routing.py` | 후보(`Route`)를 순서대로 시도하고 폴백·동시성 제한·브레이커 적용 |
| `breaker.py` | provider별 서킷 브레이커 |
| `providers/base.py` | 공통 요청(`ChatRequest`)·응답 조각(`Chunk`)·실패(`ProviderError`, `ErrorClass`) 타입 |
| `providers/ollama.py` | Ollama `/api/chat` NDJSON 스트림 → `Chunk` |
| `providers/gemini.py` | Ollama 요청 → Gemini `streamGenerateContent`(SSE) 변환, 응답 → `Chunk` |
| `providers/clova.py` | Ollama 요청 → CLOVA Studio Chat Completions v3(SSE) 변환, 응답 → `Chunk` |
| `providers/mock.py` | 테스트·장애 재현용 provider |

## API

| 경로 | 설명 |
|---|---|
| `POST /api/chat` | Ollama 형식. 스트리밍·비스트리밍 모두 지원 |
| `GET /api/tags`, `/api/version`, `/api/ps` | Ollama로 그대로 전달 |
| `GET /router/status` | 후보별 브레이커 상태와 사용 중인 동시성 자리 수 |
| `GET /healthz` | 상태 확인 |

요청의 `X-Service-Id` 헤더로 호출 서비스를 구분한다. 헤더가 없으면 `LLMOPS_DEFAULT_SERVICE_ID`를 쓴다.

## 동작

### 폴백

후보는 Ollama, Gemini, CLOVA 이미지 모델, CLOVA 추론 모델 순서다(Ollama 외에는 키와 모델을 설정한 경우만). 첫 응답 조각을 받기 전에 실패한 경우에만 다음 후보로
넘긴다. 이미 조각을 보낸 뒤 실패하면 스트림 안 `error`로 응답을 끝낸다. 다른 모델의 출력이 이어 붙거나 같은 요청이
두 번 과금되는 것을 막기 위해서다. `client_error`(4xx)는 요청 자체의 문제라 다른 후보에서도 결과가 같으므로 넘기지
않는다.

### 능력 기반 후보 선택

이미지나 JSON 스키마(`format`)를 쓰는 요청은 그 기능을 지원하는 후보에만 보낸다. 지원 여부는 모델 이름이 아니라
설정(`LLMOPS_GEMINI_VISION`, `LLMOPS_GEMINI_JSON_SCHEMA`)에서 읽는다. CLOVA는 이미지를 받는 모델과 JSON 스키마를 받는
모델이 달라서 설정 이름으로 나눈다(`LLMOPS_CLOVA_VISION_MODEL`, `LLMOPS_CLOVA_REASONING_MODEL`). 사진과 스키마를 같이
쓰는 요청은 CLOVA로 가지 않는다. 건너뛴 후보는 `unsupported`로 기록한다.

### 실패 분류

provider는 모든 상류 오류를 `ErrorClass` 값으로 분류해 올린다. 라우터는 이 값으로 폴백 여부와 브레이커 집계를
정한다.

| 값 | 의미 |
|---|---|
| `connect_refused` | 연결 즉시 거부. 프로세스 종료(OOM 등) |
| `connect_timeout` | 연결 단계 무응답. 머신 응답 불가 |
| `server_disconnect` | 생성 도중 연결 끊김 |
| `read_timeout` | 응답 대기 시간 초과 |
| `http_5xx`, `http_429` | 상류 서버 오류, 요청 한도 초과 |
| `provider_error` | 스트림 안의 `error` 필드 |
| `client_error` | 4xx. 브레이커에 세지 않는다 |
| `breaker_open` | 브레이커가 열려 호출하지 않음 |
| `queue_timeout` | 동시성 자리를 기다리다 시간 초과 |
| `unsupported` | 요청이 쓰는 기능을 후보가 지원하지 않음 |

### 타임아웃

연결 타임아웃(기본 3초)과 읽기 타임아웃(기본 300초)을 나눈다. 응답하지 않는 머신에는 OS 기본 SYN 재시도(약 135초)
대신 3초 만에 실패 처리하고, 정상 머신의 긴 추론은 끊지 않는다.

### 서킷 브레이커

후보마다 연속 실패가 `LLMOPS_BREAKER_FAILURES`(기본 3)번 쌓이면 open으로 바꿔 `LLMOPS_BREAKER_COOLDOWN`(기본 30초)
동안 그 후보를 건너뛴다. 쿨다운이 지나면 half-open에서 요청 하나만 시험으로 보낸다. 클라이언트 취소, 대기 초과,
`client_error`처럼 provider 상태와 무관하게 끝난 요청은 세지 않는다.

### 동시성 제한

Ollama는 기본 동시 1건만 처리한다. 8GB 머신에서 모델 고정 사용량이 약 4.8GB라 요청을 겹치면 메모리가 부족해진다.
자리는 첫 조각이 아니라 스트림이 끝날 때 반환한다. 자리를 `LLMOPS_QUEUE_TIMEOUT`(기본 60초) 넘게 기다리면 다음 후보로
넘긴다. 다음 후보가 없으면 계속 기다린다.

### trace

요청마다 한 건을 SQLite에 남긴다.

- provider 시도 순서와 각 시도의 결과·실패 분류
- 대기 시간, TTFT, 전체 시간, 입력·출력 토큰
- 모델 digest, system 프롬프트 지문(sha256 앞 12자), 서비스 ID

프롬프트·이미지·응답 본문은 저장하지 않고 길이와 지문만 남긴다. 클라이언트가 연결을 끊어도 남도록 동기로 쓰며,
이때 상류 스트림도 닫고 `client_cancelled`로 기록한다.

### Gemini 변환

SDK 없이 REST를 httpx로 호출한다. 연결·읽기 오류를 Ollama와 같은 `ErrorClass`로 나누려면 httpx 예외를 직접 받아야
하기 때문이다. 이미지 MIME은 base64 앞부분으로 판별한다. `429`와 `5xx`는 첫 조각 전에만 지수 백오프로 재시도한다.
응답 JSON은 경계에서 Pydantic으로 검증한다.

### CLOVA 변환

Gemini와 같은 이유로 httpx로 직접 호출하고, `429`와 `5xx`는 첫 조각 전에만 재시도한다. OpenAI 호환 API 대신 v3 전용
API를 쓰는 이유는 둘이다. 이미지 입력 형식이 호환 API 문서에 없고, 오류 코드가 덜 세분화돼 있다.

- system 메시지는 하나로 합친다(요청당 하나만 허용).
- 이미지는 `dataUri`로 보낸다. 턴당 1장, 요청당 5장을 넘으면 `unsupported`다.
- JSON 스키마는 추론 모델에만 `responseFormat`으로 보내고, 추론은 끈다(`thinking.effort: none`). 추론은
  Structured Outputs와 같이 쓸 수 없다.
- `num_predict`는 이미지 모델이면 `maxTokens`, 추론 모델이면 `maxCompletionTokens`로 보낸다.
- 옵션 값이 CLOVA 허용 범위를 벗어나거나 문서에 없는 스키마 키워드(`pattern`, `$ref` 등)가 있으면 값을 잘라 맞추지
  않고 `unsupported`로 다음 후보에 넘긴다. 잘라 맞추면 요청과 다른 출력이 나온다.
- 모델이 처리하지 못한다는 오류 코드(`40009`, `40055`, `40060`, `40063`, `40084`)는 `unsupported`, 401·403은 키 설정
  문제라 `provider_error`로 센다.
