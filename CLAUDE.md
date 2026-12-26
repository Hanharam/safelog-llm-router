# safelog-llm-router

## Commands

```bash
uv sync
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

라인 길이 100 (pyproject 기준).

## Code

- 주석은 복잡한 로직 설명, 린터 suppression(규칙명+이유), 이유가 붙은 TODO만.
- 단순하게. 요청 안 한 기능, 추상화, 설정 옵션 금지.
- provider는 주입한다. 테스트에서 monkeypatch 대신 mock provider를 넘긴다.
- 외부 응답(Ollama, Gemini)은 경계에서 Pydantic으로 검증하고 `dict[str, Any]`를 안으로 들이지 않는다.
- 모델 능력(vision 지원 등)은 config에서 읽는다. 모델 이름 문자열로 판단하지 않는다.
- 폴백 판단은 실패 종류를 값으로 표현하고 `match`로 분기한다.

## Tests

- 동작만 테스트한다. 코드가 망가지면 실패해야 의미가 있다.
- 버그 수정에는 회귀 테스트 하나.
- 외부 사실(가격, 모델명, 업스트림 기본값, 날짜)은 리터럴로 고정하지 않고 우리 코드가 보장하는 불변식을 검사한다.
- 완료라고 하기 전에 실제 Ollama로 한 번 호출해 확인한다.

## Secrets

`.env` 값은 써도 되지만 출력, 커밋, 테스트에 키 형태 리터럴을 남기지 않는다.

## Git

Conventional commits (`feat:`, `fix:`, `docs:`, `test:`, `refactor:`).
