"""provider 하나의 서킷 브레이커.

연속 실패가 failures번 쌓이면 open으로 바꿔 그 provider를 부르지 않고 건너뛰게 한다. 죽은 Ollama에
요청마다 연결을 시도하며 기다리지 않게 하려는 것이다. cooldown이 지나면 half-open에서 요청 하나만
시험으로 보내고, 성공하면 closed, 실패하면 다시 open으로 돌아가 쿨다운을 새로 센다.
결과를 알 수 없이 끝난 요청(클라이언트 취소, 대기 초과, client_error)은 어느 쪽으로도 세지 않는다.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Literal

BreakerState = Literal["closed", "open", "half_open"]


class CircuitBreaker:
    def __init__(
        self,
        failures: int = 3,
        cooldown: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.failures = failures
        self.cooldown = cooldown
        self._clock = clock
        self._state: BreakerState = "closed"
        self._consecutive = 0
        self._opened_at = 0.0
        self._probing = False

    @property
    def state(self) -> BreakerState:
        if self._state == "open" and self._clock() - self._opened_at >= self.cooldown:
            self._state = "half_open"
        return self._state

    def allow(self) -> bool:
        """요청을 보내도 되는지. half-open이면 시험 요청 하나에만 True를 준다."""
        match self.state:
            case "closed":
                return True
            case "open":
                return False
            case "half_open":
                if self._probing:
                    return False
                self._probing = True
                return True

    def record_success(self) -> None:
        self._state = "closed"
        self._consecutive = 0
        self._probing = False

    def record_failure(self) -> None:
        self._consecutive += 1
        if self._probing or self._consecutive >= self.failures:
            self._state = "open"
            self._opened_at = self._clock()
        self._probing = False

    def abandon(self) -> None:
        """결과를 모른 채 끝난 요청(클라이언트 취소, 대기 초과, 요청 쪽 잘못)."""
        self._probing = False
