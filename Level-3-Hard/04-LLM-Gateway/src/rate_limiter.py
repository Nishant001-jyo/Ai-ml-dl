"""Rate Limiter — simple in-memory sliding-window limiter per API key.
(Swap for Redis in a real multi-process deployment; the interface here —
allow(key) -> bool — would stay the same.)"""
import time
from collections import defaultdict, deque

WINDOW_SECONDS = 60
MAX_REQUESTS_PER_WINDOW = 20

_request_log = defaultdict(deque)


def allow(api_key: str) -> tuple:
    now = time.time()
    log = _request_log[api_key]
    while log and now - log[0] > WINDOW_SECONDS:
        log.popleft()
    if len(log) >= MAX_REQUESTS_PER_WINDOW:
        retry_after = round(WINDOW_SECONDS - (now - log[0]), 1)
        return False, retry_after
    log.append(now)
    return True, 0
