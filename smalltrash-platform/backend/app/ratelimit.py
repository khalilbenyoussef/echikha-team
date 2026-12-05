"""In-memory failure counters (single backend process): login and claim-code brute-force protection."""
from __future__ import annotations

import threading
import time
from collections import defaultdict, deque


class FailureLimiter:
    """At most `max_failures` failures per key in a sliding `window_s`. A success clears the key."""

    def __init__(self, max_failures: int, window_s: float, clock=time.monotonic):
        self.max_failures = max_failures
        self.window_s = window_s
        self.clock = clock
        self._fails: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def _prune(self, key: str, now: float) -> deque[float]:
        q = self._fails[key]
        while q and now - q[0] >= self.window_s:
            q.popleft()
        if not q:
            self._fails.pop(key, None)
        return q

    def retry_after(self, *keys: str) -> int:
        """Seconds to wait if any key is blocked, else 0."""
        now = self.clock()
        with self._lock:
            waits = []
            for k in keys:
                q = self._prune(k, now)
                if len(q) >= self.max_failures:
                    waits.append(int(self.window_s - (now - q[0])) + 1)
            return max(waits, default=0)

    def fail(self, *keys: str) -> None:
        now = self.clock()
        with self._lock:
            for k in keys:
                self._prune(k, now)
                self._fails[k].append(now)

    def success(self, *keys: str) -> None:
        with self._lock:
            for k in keys:
                self._fails.pop(k, None)

    def reset(self) -> None:
        with self._lock:
            self._fails.clear()
