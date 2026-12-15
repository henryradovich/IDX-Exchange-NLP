"""Per-IP sliding-window limiter, request IDs, and privacy-respecting access logs."""
from __future__ import annotations
from collections import defaultdict, deque
from time import monotonic, perf_counter
from threading import Lock
from uuid import uuid4
import hmac
import json
import logging
from fastapi import Request
from starlette.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

logger = logging.getLogger("nlp_api.requests")


class IPWindowLimiter:
    def __init__(self, limit: int = 10, window: float = 1.0):
        self.limit = max(1, limit)
        self.window = window
        self._seen = defaultdict(deque)
        self._lock = Lock()
        self._counter = 0

    def allow(self, ip: str) -> tuple[bool, float]:
        now = monotonic()
        with self._lock:
            q = self._seen[ip]
            while q and now - q[0] >= self.window:
                q.popleft()
            if len(q) >= self.limit:
                return False, max(0, self.window - (now - q[0]))
            q.append(now)
            self._counter += 1
            if self._counter % 2000 == 0:
                for k in list(self._seen):
                    old = self._seen[k]
                    while old and now - old[0] >= self.window:
                        old.popleft()
                    if not old:
                        del self._seen[k]
            return True, 0.0


class APIProtectionMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, limiter: IPWindowLimiter, api_key: str | None):
        super().__init__(app)
        self.limiter = limiter
        self.api_key = api_key

    async def dispatch(self, request: Request, call_next):
        start = perf_counter()
        request_id = uuid4().hex
        ip = request.client.host if request.client else "unknown"
        public = request.url.path in ("/health", "/docs", "/redoc", "/openapi.json")
        if self.api_key and not public and not hmac.compare_digest(request.headers.get("x-api-key", ""), self.api_key):
            response = JSONResponse({"detail": "Invalid or missing API key"}, status_code=401)
        else:
            allowed, retry = self.limiter.allow(ip)
            if not allowed:
                response = JSONResponse({"detail": "Rate limit exceeded (10 requests per second per IP if default configured)"}, status_code=429, headers={"Retry-After": str(max(1, int(retry + 0.999)))})
            else:
                response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cache-Control"] = "no-store"
        elapsed = round((perf_counter() - start) * 1000, 2)
        # Avoid logging query strings, remarks, request bodies, or API keys.
        logger.info(json.dumps({"request_id": request_id, "method": request.method,
                                "path": request.url.path, "status": response.status_code,
                                "latency_ms": elapsed}))
        return response
