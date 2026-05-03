"""
Rate limiting module for API protection
API 限流模块
"""

import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlparse

from fastapi import Request

from ml_service.config import settings
from ml_service.logger import logger


@dataclass
class RateLimitCounter:
    """
    Rate limit counter for tracking requests
    """
    count: int = 0
    start_time: float = field(default_factory=time.time)
    window_seconds: int = 60


class RateLimitStore:
    """
    In-memory rate limit store
    """
    
    def __init__(self):
        self._counters: Dict[str, RateLimitCounter] = {}
        self._lock: threading.Lock = threading.Lock()
        self._cleanup_thread: Optional[threading.Thread] = None
        self._running: bool = False
    
    def start(self) -> None:
        """
        Start the cleanup thread
        """
        self._running = True
        self._cleanup_thread = threading.Thread(target=self._cleanup_loop, daemon=True)
        self._cleanup_thread.start()
        logger.info("Rate limit store started")
    
    def stop(self) -> None:
        """
        Stop the cleanup thread
        """
        self._running = False
        logger.info("Rate limit store stopped")
    
    def _cleanup_loop(self) -> None:
        """
        Periodically clean up expired counters
        """
        while self._running:
            time.sleep(60)
            self._cleanup_expired()
    
    def _cleanup_expired(self) -> None:
        """
        Remove expired counters
        """
        with self._lock:
            now = time.time()
            keys_to_remove = []
            
            for key, counter in self._counters.items():
                elapsed = now - counter.start_time
                if elapsed > counter.window_seconds * 2:
                    keys_to_remove.append(key)
            
            for key in keys_to_remove:
                del self._counters[key]
    
    def check_and_increment(
        self,
        key: str,
        limit: int,
        window_seconds: int
    ) -> Tuple[bool, int, int, float]:
        """
        Check if request is allowed and increment counter
        
        Args:
            key: Rate limit key
            limit: Maximum requests per window
            window_seconds: Window duration in seconds
            
        Returns:
            Tuple of (allowed, current_count, limit, reset_time)
        """
        with self._lock:
            now = time.time()
            
            counter = self._counters.get(key)
            
            if counter is None or now - counter.start_time > window_seconds:
                counter = RateLimitCounter(
                    count=0,
                    start_time=now,
                    window_seconds=window_seconds
                )
                self._counters[key] = counter
            
            if counter.count >= limit:
                reset_time = counter.start_time + window_seconds
                return False, counter.count, limit, reset_time
            
            counter.count += 1
            reset_time = counter.start_time + window_seconds
            
            return True, counter.count, limit, reset_time
    
    def reset(self, key: str) -> None:
        """
        Reset counter for a key
        
        Args:
            key: Rate limit key
        """
        with self._lock:
            if key in self._counters:
                del self._counters[key]
    
    def get_current_count(self, key: str) -> int:
        """
        Get current count for a key
        
        Args:
            key: Rate limit key
            
        Returns:
            Current count
        """
        with self._lock:
            counter = self._counters.get(key)
            return counter.count if counter else 0


_rate_limit_store: Optional[RateLimitStore] = None


def init_rate_limiter() -> None:
    """
    Initialize rate limiter
    """
    global _rate_limit_store
    
    _rate_limit_store = RateLimitStore()
    _rate_limit_store.start()
    
    logger.info("Rate limiter initialized")


def stop_rate_limiter() -> None:
    """
    Stop rate limiter
    """
    global _rate_limit_store
    
    if _rate_limit_store:
        _rate_limit_store.stop()
        _rate_limit_store = None


def get_client_ip(request: Request) -> str:
    """
    Get client IP from request
    
    Args:
        request: FastAPI request object
        
    Returns:
        Client IP address
    """
    x_forwarded_for = request.headers.get('X-Forwarded-For')
    if x_forwarded_for:
        return x_forwarded_for.split(',')[0].strip()
    
    x_real_ip = request.headers.get('X-Real-IP')
    if x_real_ip:
        return x_real_ip
    
    client_host = request.client.host if request.client else 'unknown'
    return client_host


def is_bypass_ip(ip: str) -> bool:
    """
    Check if IP should bypass rate limiting
    
    Args:
        ip: IP address
        
    Returns:
        True if should bypass, False otherwise
    """
    bypass_ips = getattr(settings, 'RATE_LIMIT_BYPASS_IPS', [
        '127.0.0.1',
        '::1'
    ])
    
    return ip in bypass_ips


def get_rate_limit_config(strategy_type: str) -> Tuple[int, int, bool]:
    """
    Get rate limit configuration for a strategy
    
    Args:
        strategy_type: Strategy type (ip, api_key, user)
        
    Returns:
        Tuple of (limit, window_seconds, enabled)
    """
    strategies = getattr(settings, 'RATE_LIMIT_STRATEGIES', [])
    
    for strategy in strategies:
        if strategy.get('type') == strategy_type:
            return (
                strategy.get('limit', getattr(settings, 'RATE_LIMIT_DEFAULT_LIMIT', 100)),
                strategy.get('window_seconds', getattr(settings, 'RATE_LIMIT_DEFAULT_WINDOW_SECONDS', 60)),
                strategy.get('enabled', True)
            )
    
    return (
        getattr(settings, 'RATE_LIMIT_DEFAULT_LIMIT', 100),
        getattr(settings, 'RATE_LIMIT_DEFAULT_WINDOW_SECONDS', 60),
        True
    )


def check_rate_limit(
    key: str,
    limit: int,
    window_seconds: int
) -> Tuple[bool, int, int, float]:
    """
    Check rate limit for a key
    
    Args:
        key: Rate limit key
        limit: Maximum requests
        window_seconds: Window duration
        
    Returns:
        Tuple of (allowed, current_count, limit, reset_time)
    """
    if not getattr(settings, 'RATE_LIMIT_ENABLED', True):
        return True, 1, 1000, time.time() + 3600
    
    if _rate_limit_store is None:
        return True, 1, 1000, time.time() + 3600
    
    return _rate_limit_store.check_and_increment(key, limit, window_seconds)


def check_ip_rate_limit(request: Request) -> Tuple[bool, int, int, float]:
    """
    Check rate limit by IP
    
    Args:
        request: FastAPI request object
        
    Returns:
        Tuple of (allowed, current_count, limit, reset_time)
    """
    if not getattr(settings, 'RATE_LIMIT_ENABLED', True):
        return True, 1, 1000, time.time() + 3600
    
    ip = get_client_ip(request)
    
    if is_bypass_ip(ip):
        return True, 1, 1000, time.time() + 3600
    
    limit, window_seconds, enabled = get_rate_limit_config('ip')
    
    if not enabled:
        return True, 1, 1000, time.time() + 3600
    
    key = f"ip:{ip}"
    
    return check_rate_limit(key, limit, window_seconds)


def check_api_key_rate_limit(api_key: str, api_key_info: Any = None) -> Tuple[bool, int, int, float]:
    """
    Check rate limit by API key
    
    Args:
        api_key: API key
        api_key_info: API key info object
        
    Returns:
        Tuple of (allowed, current_count, limit, reset_time)
    """
    if not getattr(settings, 'RATE_LIMIT_ENABLED', True):
        return True, 1, 1000, time.time() + 3600
    
    limit, window_seconds, enabled = get_rate_limit_config('api_key')
    
    if not enabled:
        return True, 1, 1000, time.time() + 3600
    
    if api_key_info and hasattr(api_key_info, 'rate_limit'):
        limit = api_key_info.rate_limit
    
    key = f"apikey:{api_key[:16]}" if api_key else "apikey:unknown"
    
    return check_rate_limit(key, limit, window_seconds)


def check_user_rate_limit(user_id: str) -> Tuple[bool, int, int, float]:
    """
    Check rate limit by user ID
    
    Args:
        user_id: User ID
        
    Returns:
        Tuple of (allowed, current_count, limit, reset_time)
    """
    if not getattr(settings, 'RATE_LIMIT_ENABLED', True):
        return True, 1, 1000, time.time() + 3600
    
    limit, window_seconds, enabled = get_rate_limit_config('user')
    
    if not enabled:
        return True, 1, 1000, time.time() + 3600
    
    key = f"user:{user_id}"
    
    return check_rate_limit(key, limit, window_seconds)


def set_rate_limit_headers(
    response_headers: Dict[str, str],
    remaining: int,
    limit: int,
    reset_time: float
) -> None:
    """
    Set rate limit headers on response
    
    Args:
        response_headers: Response headers dict
        remaining: Remaining requests
        limit: Maximum requests
        reset_time: Reset time timestamp
    """
    headers_config = getattr(settings, 'RATE_LIMIT_HEADERS', {})
    
    limit_header = headers_config.get('limit', 'X-RateLimit-Limit')
    remaining_header = headers_config.get('remaining', 'X-RateLimit-Remaining')
    reset_header = headers_config.get('reset', 'X-RateLimit-Reset')
    
    response_headers[limit_header] = str(limit)
    response_headers[remaining_header] = str(max(0, remaining - 1))
    response_headers[reset_header] = str(int(reset_time))


def set_rate_limit_exceeded_headers(
    response_headers: Dict[str, str],
    limit: int,
    retry_after: int
) -> None:
    """
    Set rate limit exceeded headers
    
    Args:
        response_headers: Response headers dict
        limit: Maximum requests
        retry_after: Seconds to retry after
    """
    headers_config = getattr(settings, 'RATE_LIMIT_HEADERS', {})
    
    limit_header = headers_config.get('limit', 'X-RateLimit-Limit')
    retry_after_header = headers_config.get('retry_after', 'Retry-After')
    
    response_headers[limit_header] = str(limit)
    response_headers[retry_after_header] = str(retry_after)
