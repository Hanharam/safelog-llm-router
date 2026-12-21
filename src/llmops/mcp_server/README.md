# mcp_server

라우터가 남긴 trace, Ollama 상태와 로그를 읽기 전용 도구로 제공하는 MCP 서버. stdio로 실행되며 Claude Code 같은
에이전트가 장애를 조사할 때 쓴다.

```bash
claude mcp add llm-ops -- uv run --directory "$PWD" llmops-mcp
```

## 파일

| 파일 | 역할 |
|---|---|
| `server.py` | MCP 서버와 도구 정의. trace DB·Ollama API·라우터 상태 조회 |
| `models.py` | 도구 입출력 모델. 모든 결과는 이 모델로 검증되어 structured content로 나간다 |
| `metrics.py` | trace 목록을 그룹별 메트릭으로 집계 |
| `diagnose.py` | 실패 trace를 시간 구간으로 묶고 구간별 근거 수집 |
| `ollama_log.py` | Ollama 서버 로그를 시각이 붙은 줄로 파싱 |

## 도구

| 도구 | 내용 |
|---|---|
| `list_traces` | 최근 호출 목록 (status, provider, service_id 필터) |
| `get_trace` | 한 건의 시도 순서, 실패 분류, 대기·TTFT·전체 시간, 토큰 |
| `llm_metrics` | provider·모델·프롬프트·서비스별 건수, 오류율, 폴백율, p50/p95, 출력 토큰/초, 비용 |
| `ollama_status` | Ollama 버전과 로드된 모델, ollama·llama-server RSS, 라우터 브레이커 상태 |
| `diagnose` | 실패를 시간 구간으로 묶고 구간마다 근거를 모음 |

## 데이터 소스

| 소스 | 설정 | 비고 |
|---|---|---|
| trace DB | `LLMOPS_DB_PATH` | 도구 호출마다 읽기 전용으로 연다. 라우터보다 먼저 떠도 된다 |
| Ollama 로그 | `LLMOPS_OLLAMA_LOG_PATH` | `ollama serve` 출력을 파일로 리다이렉트해야 남는다 |
| Ollama API | `LLMOPS_OLLAMA_URL` | 버전, 로드된 모델 |
| 라우터 상태 | `LLMOPS_ROUTER_URL` | `/router/status` |

닿지 않는 소스는 예외로 실패하지 않고 그 사실을 결과 필드에 남긴다. 외부 응답은 경계에서 Pydantic으로 검증한다.

## 설계 결정

### 원인을 판정하지 않는다

`diagnose`는 집계한 사실만 돌려준다. 실패 구간마다 다음을 붙인다.

- `error_class`별 건수, provider별 시도 결과
- 폴백으로 처리된 요청, 브레이커 열림, 대기 초과
- 구간 전후 Ollama 로그 신호: llama-server 재시작 시각, prompt cache 크기(MiB) 추이, ERROR/WARN 줄
- 직전 정상 구간의 p50 TTFT

진단 규칙을 코드에 고정하면 규칙에 없는 장애는 놓친다. 같은 근거를 보고 원인을 정하는 일은 도구를 부르는 에이전트가
한다.

### 시각 정렬

trace 시각은 epoch 초와 함께 로컬 시간대 ISO 문자열로 내보낸다. Ollama 로그가 로컬 시각이라 바로 비교할 수 있게
하기 위해서다. llama-server 출력 줄에는 시각이 없어 바로 앞 Ollama 줄의 시각을 이어받는다.

### 메트릭 기준

- 오류율은 `status=error`만 센다. 클라이언트 취소(`client_cancelled`)는 provider 실패가 아니라서 따로 센다.
- 폴백율은 끝까지 처리된 요청 가운데 폴백한 비율이다.
- 응답한 provider가 없는 실패는 처음 실제로 시도한 provider로 묶는다. provider가 죽어 있던 구간의 실패가 그
  provider의 오류율에 잡히게 하기 위해서다.
- 분위수는 nearest-rank, 출력 토큰/초는 생성 구간(전체 시간 − TTFT) 합으로 출력 토큰 합을 나눈 값이다.
