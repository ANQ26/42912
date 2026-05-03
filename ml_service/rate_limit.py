"""
限流中间件模块
支持基于 IP、用户、API Key 的多种限流策略
使用令牌桶算法实现平滑限流
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from functools import wraps
from typing import Any, Callable, Dict, List, Optional
import asyncio
import time

from fastapi import Depends, Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from ml_service.config import settings
from ml_service.logger import logger


class RateLimitStrategy(Enum):
    FIXED_WINDOW = "fixed_window"
    SLIDING_WINDOW = "sliding_window"
    TOKEN_BUCKET = "token_bucket"


class RateLimitScope(Enum):
    IP = "ip"
    USER = "user"
    API_KEY = "api_key"
    ENDPOINT = "endpoint"
    GLOBAL = "global"


@dataclass
class RateLimitConfig:
    strategy: RateLimitStrategy = RateLimitStrategy.TOKEN_BUCKET
    requests_per_second: float = 10.0
    burst_size: int = 20
    window_seconds: int = 60
    enabled: bool = True


@dataclass
class TokenBucket:
    key: str
    tokens: float
    max_tokens: float
    refill_rate: float
    last_refill: float = field(default_factory=time.time)


@dataclass
class SlidingWindow:
    key: str
    window_size: int
    requests: List[float] = field(default_factory=list)


@dataclass
class RateLimitInfo:
    key: str
    scope: str
    limit: int
    remaining: int
    reset: int
    used: int


class BaseRateLimiter(ABC):
    @abstractmethod
    async def try_acquire(self, key: str, amount: int = 1) -> bool:
        pass
    
    @abstractmethod
    async def get_remaining(self, key: str) -> int:
        pass
    
    @abstractmethod
    async def reset(self, key: str):
        pass


class InMemoryTokenBucketLimiter(BaseRateLimiter):
    def __init__(self, default_rate: float = 10.0, default_burst: int = 20):
        self.default_rate = default_rate
        self.default_burst = default_burst
        self.buckets: Dict[str, TokenBucket] = {}
        self._lock = asyncio.Lock()
        
        logger.info(f"In-memory token bucket limiter initialized: rate={default_rate}/s, burst={default_burst}")
    
    def _get_or_create_bucket(self, key: str, rate: Optional[float] = None, burst: Optional[int] = None) -> TokenBucket:
        if key not in self.buckets:
            r = rate if rate is not None else self.default_rate
            b = burst if burst is not None else self.default_burst
            self.buckets[key] = TokenBucket(
                key=key,
                tokens=float(b),
                max_tokens=float(b),
                refill_rate=r
            )
        
        return self.buckets[key]
    
    def _refill_bucket(self, bucket: TokenBucket):
        now = time.time()
        elapsed = now - bucket.last_refill
        
        if elapsed > 0:
            new_tokens = elapsed * bucket.refill_rate
            bucket.tokens = min(bucket.max_tokens, bucket.tokens + new_tokens)
            bucket.last_refill = now
    
    async def try_acquire(self, key: str, amount: int = 1) -> bool:
        async with self._lock:
            bucket = self._get_or_create_bucket(key)
            self._refill_bucket(bucket)
            
            if bucket.tokens >= amount:
                bucket.tokens -= amount
                return True
            
            return False
    
    async def get_remaining(self, key: str) -> int:
        async with self._lock:
            if key not in self.buckets:
                return self.default_burst
            
            bucket = self._get_or_create_bucket(key)
            self._refill_bucket(bucket)
            
            return int(bucket.tokens)
    
    async def get_rate_limit_info(self, key: str) -> RateLimitInfo:
        async with self._lock:
            bucket = self._get_or_create_bucket(key)
            self._refill_bucket(bucket)
            
            used = int(bucket.max_tokens - bucket.tokens)
            
            return RateLimitInfo(
                key=key,
                scope="token_bucket",
                limit=int(bucket.max_tokens),
                remaining=int(bucket.tokens),
                reset=int(bucket.last_refill + (bucket.max_tokens / bucket.refill_rate)),
                used=used
            )
    
    async def reset(self, key: str):
        async with self._lock:
            if key in self.buckets:
                bucket = self.buckets[key]
                bucket.tokens = bucket.max_tokens
                bucket.last_refill = time.time()


class InMemorySlidingWindowLimiter(BaseRateLimiter):
    def __init__(self, window_seconds: int = 60, max_requests: int = 600):
        self.window_seconds = window_seconds
        self.max_requests = max_requests
        self.windows: Dict[str, SlidingWindow] = {}
        self._lock = asyncio.Lock()
        
        logger.info(f"In-memory sliding window limiter initialized: window={window_seconds}s, max={max_requests}")
    
    def _cleanup_old_requests(self, window: SlidingWindow, now: float):
        cutoff = now - window.window_size
        window.requests = [t for t in window.requests if t > cutoff]
    
    async def try_acquire(self, key: str, amount: int = 1) -> bool:
        async with self._lock:
            now = time.time()
            
            if key not in self.windows:
                self.windows[key] = SlidingWindow(
                    key=key,
                    window_size=self.window_seconds
                )
            
            window = self.windows[key]
            self._cleanup_old_requests(window, now)
            
            if len(window.requests) + amount <= self.max_requests:
                for _ in range(amount):
                    window.requests.append(now)
                return True
            
            return False
    
    async def get_remaining(self, key: str) -> int:
        async with self._lock:
            if key not in self.windows:
                return self.max_requests
            
            now = time.time()
            window = self.windows[key]
            self._cleanup_old_requests(window, now)
            
            return max(0, self.max_requests - len(window.requests))
    
    async def reset(self, key: str):
        async with self._lock:
            if key in self.windows:
                self.windows[key].requests = []


class RateLimitManager:
    def __init__(self):
        self.enabled = getattr(settings, "RATE_LIMIT_ENABLED", True)
        
        default_rate = getattr(settings, "RATE_LIMIT_REQUESTS_PER_SECOND", 10.0)
        default_burst = getattr(settings, "RATE_LIMIT_BURST", 20)
        
        self.token_bucket_limiter = InMemoryTokenBucketLimiter(
            default_rate=default_rate,
            default_burst=default_burst
        )
        
        window_seconds = getattr(settings, "RATE_LIMIT_WINDOW_SECONDS", 60)
        max_requests = getattr(settings, "RATE_LIMIT_MAX_REQUESTS", 600)
        
        self.sliding_window_limiter = InMemorySlidingWindowLimiter(
            window_seconds=window_seconds,
            max_requests=max_requests
        )
        
        self.custom_limits: Dict[str, RateLimitConfig] = {}
        
        self._endpoint_limits: Dict[str, RateLimitConfig] = {}
        
        logger.info(f"Rate limit manager initialized, enabled: {self.enabled}")
    
    def set_endpoint_limit(
        self,
        endpoint: str,
        requests_per_second: float = 5.0,
        burst_size: int = 10,
        strategy: RateLimitStrategy = RateLimitStrategy.TOKEN_BUCKET
    ):
        self._endpoint_limits[endpoint] = RateLimitConfig(
            strategy=strategy,
            requests_per_second=requests_per_second,
            burst_size=burst_size
        )
        logger.info(f"Set rate limit for endpoint {endpoint}: {requests_per_second}/s, burst={burst_size}")
    
    def get_client_key(self, request: Request, auth_info: Optional[Dict[str, Any]] = None) -> str:
        if auth_info:
            key_id = auth_info.get("key_id")
            if key_id:
                return f"api_key:{key_id}"
            
            subject = auth_info.get("subject")
            if subject:
                return f"user:{subject}"
        
        client_ip = self._get_client_ip(request)
        return f"ip:{client_ip}"
    
    def _get_client_ip(self, request: Request) -> str:
        x_forwarded_for = request.headers.get("X-Forwarded-For")
        if x_forwarded_for:
            return x_forwarded_for.split(",")[0].strip()
        
        x_real_ip = request.headers.get("X-Real-IP")
        if x_real_ip:
            return x_real_ip
        
        return request.client.host if request.client else "unknown"
    
    async def check_rate_limit(
        self,
        request: Request,
        auth_info: Optional[Dict[str, Any]] = None
    ) -> tuple[bool, Optional[RateLimitInfo]]:
        if not self.enabled:
            return True, None
        
        endpoint = request.url.path
        client_key = self.get_client_key(request, auth_info)
        
        endpoint_config = self._endpoint_limits.get(endpoint)
        
        combined_key = f"{endpoint}:{client_key}"
        
        if endpoint_config and endpoint_config.strategy == RateLimitStrategy.SLIDING_WINDOW:
            allowed = await self.sliding_window_limiter.try_acquire(combined_key)
            if not allowed:
                remaining = await self.sliding_window_limiter.get_remaining(combined_key)
                info = RateLimitInfo(
                    key=combined_key,
                    scope="sliding_window",
                    limit=self.sliding_window_limiter.max_requests,
                    remaining=remaining,
                    reset=int(time.time() + self.sliding_window_limiter.window_seconds),
                    used=self.sliding_window_limiter.max_requests - remaining
                )
                return False, info
        else:
            rate = None
            burst = None
            if endpoint_config:
                rate = endpoint_config.requests_per_second
                burst = endpoint_config.burst_size
            
            allowed = await self.token_bucket_limiter.try_acquire(combined_key)
            if not allowed:
                info = await self.token_bucket_limiter.get_rate_limit_info(combined_key)
                return False, info
        
        info = await self.token_bucket_limiter.get_rate_limit_info(combined_key)
        return True, info
    
    def add_rate_limit_headers(self, response: Response, rate_limit_info: Optional[RateLimitInfo]):
        if rate_limit_info is None:
            return
        
        response.headers["X-RateLimit-Limit"] = str(rate_limit_info.limit)
        response.headers["X-RateLimit-Remaining"] = str(rate_limit_info.remaining)
        response.headers["X-RateLimit-Used"] = str(rate_limit_info.used)
        response.headers["X-RateLimit-Reset"] = str(rate_limit_info.reset)


rate_limit_manager = RateLimitManager()


class RateLimitMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        if not rate_limit_manager.enabled:
            return await call_next(request)
        
        path = request.url.path
        
        if path in ["/health", "/docs", "/openapi.json", "/"]:
            return await call_next(request)
        
        auth_info = None
        try:
            from ml_service.auth import auth_manager
            auth_info = await auth_manager.authenticate(request)
        except Exception:
            pass
        
        allowed, rate_limit_info = await rate_limit_manager.check_rate_limit(request, auth_info)
        
        if not allowed:
            from ml_service.exceptions import RateLimitExceededException
            
            retry_after = 60
            if rate_limit_info:
                retry_after = max(1, rate_limit_info.reset - int(time.time()))
            
            response = JSONResponse(
                status_code=429,
                content={
                    "code": 1005,
                    "message": "请求频率超限，请稍后重试",
                    "details": {
                        "retry_after": retry_after,
                        "limit": rate_limit_info.limit if rate_limit_info else 0,
                        "remaining": 0
                    },
                    "timestamp": datetime.now().isoformat()
                }
            )
            
            response.headers["Retry-After"] = str(retry_after)
            if rate_limit_info:
                rate_limit_manager.add_rate_limit_headers(response, rate_limit_info)
            
            logger.warning(f"Rate limit exceeded for path: {path}, client: {rate_limit_manager.get_client_key(request, auth_info)}")
            
            return response
        
        response = await call_next(request)
        
        if rate_limit_info:
            rate_limit_manager.add_rate_limit_headers(response, rate_limit_info)
        
        return response


def rate_limit(
    requests_per_second: float = 5.0,
    burst_size: int = 10,
    strategy: RateLimitStrategy = RateLimitStrategy.TOKEN_BUCKET
):
    def decorator(func: Callable) -> Callable:
        endpoint = func.__name__
        rate_limit_manager.set_endpoint_limit(
            endpoint=endpoint,
            requests_per_second=requests_per_second,
            burst_size=burst_size,
            strategy=strategy
        )
        
        @wraps(func)
        async def wrapper(*args, **kwargs):
            return await func(*args, **kwargs)
        
        return wrapper
    
    return decorator
