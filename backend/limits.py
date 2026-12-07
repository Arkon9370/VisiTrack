from collections import OrderedDict
from threading import Lock
from time import monotonic

from fastapi import HTTPException, Request


class RateLimiter:
    """Bounded, fixed-window counters shared by HTTP and websocket handlers."""

    def __init__(self, limit: int, seconds: int) -> None:
        self.limit = limit
        self.seconds = seconds
        self.entries: OrderedDict[str, tuple[float, int]] = OrderedDict()
        self.lock = Lock()

    def check(self, key: str) -> None:
        now = monotonic()
        with self.lock:
            while self.entries:
                oldest = next(iter(self.entries))
                if self.entries[oldest][0] > now and len(self.entries) < 8192:
                    break
                self.entries.popitem(last=False)
            until, count = self.entries.get(key, (now + self.seconds, 0))
            if until <= now:
                until, count = now + self.seconds, 0
            if count >= self.limit:
                raise HTTPException(429, "Too many attempts. Wait before trying again.",
                                    headers={"Retry-After": str(max(1, int(until - now)))})
            self.entries[key] = (until, count + 1)

    def clear(self, key: str) -> None:
        with self.lock:
            self.entries.pop(key, None)


def peer(request: Request) -> str:
    return request.client.host if request.client else "unknown"


kiosk_limit = RateLimiter(360, 60)


def limit_kiosk(request: Request) -> None:
    kiosk_limit.check(peer(request))
