"""Sliding-window rate limiting (per client IP, in memory) and optional API-key check. For multi-instance deployments use a shared store/proxy."""
import hmac, time
from collections import defaultdict, deque
from fastapi import HTTPException, Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse


class RateLimiter(BaseHTTPMiddleware):
    def __init__(self, app, per_min: int, upload_per_min: int):
        super().__init__(app); self.per_min, self.upload_per_min = per_min, upload_per_min; self.hits = defaultdict(deque)

    async def dispatch(self, request: Request, call_next):
        if request.url.path.startswith("/api/"):
            ip = request.client.host if request.client else "?"; now = time.monotonic()
            upload = request.url.path.endswith("/predict/batch"); key = (ip, upload); lim = self.upload_per_min if upload else self.per_min
            q = self.hits[key]
            while q and now - q[0] > 60: q.popleft()
            if len(q) >= lim:
                return JSONResponse({"detail": "Rate limit exceeded. Try again in a minute."}, status_code=429, headers={"Retry-After": "60"})
            q.append(now)
        return await call_next(request)


def require_key(settings):
    def dep(request: Request):
        if settings.api_key and not hmac.compare_digest(request.headers.get("x-api-key", ""), settings.api_key):
            raise HTTPException(401, "Missing or invalid X-API-Key header")
    return dep
