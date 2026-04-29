"""
熔断、重试和降级策略模块
实现 Circuit Breaker 模式，支持重试机制和优雅降级
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from functools import wraps
from typing import Any, Callable, Dict, List, Optional, Type, Union
import asyncio
import time

from ml_service.logger import logger


class CircuitState(Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class FailureType(Enum):
    TIMEOUT = "timeout"
    EXCEPTION = "exception"
    RATE_LIMIT = "rate_limit"
    RESOURCE_EXHAUSTED = "resource_exhausted"


@dataclass
class CircuitConfig:
    failure_threshold: int = 5
    timeout_seconds: float = 30.0
    recovery_timeout_seconds: float = 60.0
    success_threshold: int = 3
    excluded_exceptions: List[Type[Exception]] = field(default_factory=list)
    fallback_function: Optional[Callable] = None


@dataclass
class CircuitStats:
    state: CircuitState = CircuitState.CLOSED
    failure_count: int = 0
    success_count: int = 0
    last_failure_time: Optional[datetime] = None
    last_success_time: Optional[datetime] = None
    last_state_change_time: Optional[datetime] = None
    total_failures: int = 0
    total_successes: int = 0
    total_timeouts: int = 0


class CircuitBreaker:
    def __init__(self, name: str, config: Optional[CircuitConfig] = None):
        self.name = name
        self.config = config or CircuitConfig()
        self.stats = CircuitStats()
        self._lock = asyncio.Lock()
        
        logger.info(f"Circuit breaker '{name}' initialized with config: {self.config}")
    
    async def _update_state(self, new_state: CircuitState):
        old_state = self.stats.state
        if old_state != new_state:
            self.stats.state = new_state
            self.stats.last_state_change_time = datetime.now()
            logger.warning(
                f"Circuit breaker '{self.name}' state changed: {old_state.value} -> {new_state.value}"
            )
    
    async def record_success(self):
        async with self._lock:
            self.stats.success_count += 1
            self.stats.total_successes += 1
            self.stats.last_success_time = datetime.now()
            
            if self.stats.state == CircuitState.HALF_OPEN:
                if self.stats.success_count >= self.config.success_threshold:
                    await self._update_state(CircuitState.CLOSED)
                    self.stats.failure_count = 0
                    self.stats.success_count = 0
            
            elif self.stats.state == CircuitState.CLOSED:
                self.stats.failure_count = 0
    
    async def record_failure(self, failure_type: Optional[FailureType] = None):
        async with self._lock:
            self.stats.failure_count += 1
            self.stats.total_failures += 1
            self.stats.last_failure_time = datetime.now()
            
            if failure_type == FailureType.TIMEOUT:
                self.stats.total_timeouts += 1
            
            if self.stats.state == CircuitState.CLOSED:
                if self.stats.failure_count >= self.config.failure_threshold:
                    await self._update_state(CircuitState.OPEN)
                    self.stats.success_count = 0
            
            elif self.stats.state == CircuitState.HALF_OPEN:
                await self._update_state(CircuitState.OPEN)
                self.stats.success_count = 0
    
    async def can_execute(self) -> bool:
        async with self._lock:
            if self.stats.state == CircuitState.CLOSED:
                return True
            
            if self.stats.state == CircuitState.HALF_OPEN:
                return True
            
            if self.stats.state == CircuitState.OPEN:
                if self.stats.last_state_change_time:
                    elapsed = (datetime.now() - self.stats.last_state_change_time).total_seconds()
                    if elapsed >= self.config.recovery_timeout_seconds:
                        await self._update_state(CircuitState.HALF_OPEN)
                        return True
                
                return False
            
            return True
    
    def is_excluded_exception(self, exc: Exception) -> bool:
        for exc_type in self.config.excluded_exceptions:
            if isinstance(exc, exc_type):
                return True
        return False
    
    def get_stats(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "state": self.stats.state.value,
            "failure_count": self.stats.failure_count,
            "success_count": self.stats.success_count,
            "total_failures": self.stats.total_failures,
            "total_successes": self.stats.total_successes,
            "total_timeouts": self.stats.total_timeouts,
            "last_failure_time": self.stats.last_failure_time.isoformat() if self.stats.last_failure_time else None,
            "last_success_time": self.stats.last_success_time.isoformat() if self.stats.last_success_time else None,
            "last_state_change_time": self.stats.last_state_change_time.isoformat() if self.stats.last_state_change_time else None,
            "config": {
                "failure_threshold": self.config.failure_threshold,
                "timeout_seconds": self.config.timeout_seconds,
                "recovery_timeout_seconds": self.config.recovery_timeout_seconds,
                "success_threshold": self.config.success_threshold
            }
        }


class RetryConfig:
    def __init__(
        self,
        max_attempts: int = 3,
        initial_delay_seconds: float = 1.0,
        max_delay_seconds: float = 30.0,
        backoff_multiplier: float = 2.0,
        jitter: bool = True,
        retry_exceptions: Optional[List[Type[Exception]]] = None,
        stop_on_exceptions: Optional[List[Type[Exception]]] = None
    ):
        self.max_attempts = max_attempts
        self.initial_delay_seconds = initial_delay_seconds
        self.max_delay_seconds = max_delay_seconds
        self.backoff_multiplier = backoff_multiplier
        self.jitter = jitter
        self.retry_exceptions = retry_exceptions or [Exception]
        self.stop_on_exceptions = stop_on_exceptions or []
    
    def calculate_delay(self, attempt: int) -> float:
        delay = self.initial_delay_seconds * (self.backoff_multiplier ** (attempt - 1))
        
        if self.jitter:
            import random
            delay = delay * (0.5 + random.random())
        
        return min(delay, self.max_delay_seconds)
    
    def should_retry(self, exception: Exception, attempt: int) -> bool:
        if attempt >= self.max_attempts:
            return False
        
        for exc_type in self.stop_on_exceptions:
            if isinstance(exception, exc_type):
                return False
        
        for exc_type in self.retry_exceptions:
            if isinstance(exception, exc_type):
                return True
        
        return False


class CircuitBreakerManager:
    def __init__(self):
        self.circuits: Dict[str, CircuitBreaker] = {}
        self._default_config = CircuitConfig()
        
        logger.info("Circuit breaker manager initialized")
    
    def get_or_create(
        self,
        name: str,
        config: Optional[CircuitConfig] = None
    ) -> CircuitBreaker:
        if name not in self.circuits:
            self.circuits[name] = CircuitBreaker(
                name=name,
                config=config or self._default_config
            )
        return self.circuits[name]
    
    def get_all_stats(self) -> Dict[str, Dict[str, Any]]:
        return {name: cb.get_stats() for name, cb in self.circuits.items()}
    
    def reset_all(self):
        for cb in self.circuits.values():
            cb.stats = CircuitStats()
        logger.info("All circuit breakers reset")


circuit_manager = CircuitBreakerManager()


def circuit(
    name: Optional[str] = None,
    failure_threshold: int = 5,
    timeout_seconds: float = 30.0,
    recovery_timeout_seconds: float = 60.0,
    success_threshold: int = 3,
    fallback: Optional[Callable] = None,
    excluded_exceptions: Optional[List[Type[Exception]]] = None
):
    def decorator(func: Callable) -> Callable:
        circuit_name = name or func.__name__
        
        config = CircuitConfig(
            failure_threshold=failure_threshold,
            timeout_seconds=timeout_seconds,
            recovery_timeout_seconds=recovery_timeout_seconds,
            success_threshold=success_threshold,
            excluded_exceptions=excluded_exceptions or [],
            fallback_function=fallback
        )
        
        cb = circuit_manager.get_or_create(circuit_name, config)
        
        @wraps(func)
        async def wrapper(*args, **kwargs):
            if not await cb.can_execute():
                if cb.config.fallback_function:
                    logger.warning(f"Circuit '{circuit_name}' is OPEN, executing fallback")
                    return await cb.config.fallback_function(*args, **kwargs)
                
                from ml_service.exceptions import ServiceUnavailableException
                raise ServiceUnavailableException(
                    message=f"服务暂时不可用: {circuit_name}",
                    retry_after=int(cb.config.recovery_timeout_seconds),
                    details={
                        "circuit_name": circuit_name,
                        "state": cb.stats.state.value,
                        "last_failure": cb.stats.last_failure_time.isoformat() if cb.stats.last_failure_time else None
                    }
                )
            
            try:
                start_time = time.time()
                result = await asyncio.wait_for(
                    func(*args, **kwargs),
                    timeout=cb.config.timeout_seconds
                )
                elapsed = time.time() - start_time
                
                await cb.record_success()
                logger.debug(f"Circuit '{circuit_name}' execution succeeded in {elapsed:.3f}s")
                
                return result
                
            except asyncio.TimeoutError:
                await cb.record_failure(FailureType.TIMEOUT)
                logger.error(f"Circuit '{circuit_name}' execution timed out after {cb.config.timeout_seconds}s")
                
                if cb.config.fallback_function:
                    return await cb.config.fallback_function(*args, **kwargs)
                
                from ml_service.exceptions import TimeoutException
                raise TimeoutException(
                    message=f"请求超时: {circuit_name}",
                    details={"circuit_name": circuit_name}
                )
                
            except Exception as e:
                if cb.is_excluded_exception(e):
                    logger.debug(f"Circuit '{circuit_name}' excluded exception: {type(e).__name__}")
                    raise
                
                await cb.record_failure(FailureType.EXCEPTION)
                logger.error(f"Circuit '{circuit_name}' execution failed: {type(e).__name__}: {e}")
                
                if cb.config.fallback_function:
                    return await cb.config.fallback_function(*args, **kwargs)
                
                raise
        
        return wrapper
    
    return decorator


def retry(
    max_attempts: int = 3,
    initial_delay_seconds: float = 1.0,
    max_delay_seconds: float = 30.0,
    backoff_multiplier: float = 2.0,
    jitter: bool = True,
    retry_exceptions: Optional[List[Type[Exception]]] = None,
    stop_on_exceptions: Optional[List[Type[Exception]]] = None
):
    config = RetryConfig(
        max_attempts=max_attempts,
        initial_delay_seconds=initial_delay_seconds,
        max_delay_seconds=max_delay_seconds,
        backoff_multiplier=backoff_multiplier,
        jitter=jitter,
        retry_exceptions=retry_exceptions,
        stop_on_exceptions=stop_on_exceptions
    )
    
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def wrapper(*args, **kwargs):
            last_exception = None
            
            for attempt in range(1, config.max_attempts + 1):
                try:
                    result = await func(*args, **kwargs)
                    
                    if attempt > 1:
                        logger.info(f"Retry succeeded on attempt {attempt} for {func.__name__}")
                    
                    return result
                    
                except Exception as e:
                    last_exception = e
                    
                    if not config.should_retry(e, attempt):
                        logger.warning(
                            f"Not retrying {func.__name__} on attempt {attempt}: {type(e).__name__}"
                        )
                        raise
                    
                    if attempt < config.max_attempts:
                        delay = config.calculate_delay(attempt)
                        logger.warning(
                            f"Retrying {func.__name__} in {delay:.2f}s "
                            f"(attempt {attempt}/{config.max_attempts}): {type(e).__name__}"
                        )
                        await asyncio.sleep(delay)
            
            if last_exception:
                logger.error(f"All retry attempts failed for {func.__name__}")
                raise last_exception
        
        return wrapper
    
    return decorator


class FallbackStrategy(ABC):
    @abstractmethod
    async def execute(self, *args, **kwargs) -> Any:
        pass


class DefaultValueFallback(FallbackStrategy):
    def __init__(self, default_value: Any):
        self.default_value = default_value
    
    async def execute(self, *args, **kwargs) -> Any:
        logger.warning(f"Returning default value due to fallback")
        return self.default_value


class CachedResultFallback(FallbackStrategy):
    def __init__(self, cache_key: str, cache_ttl_seconds: int = 300):
        self.cache_key = cache_key
        self.cache_ttl_seconds = cache_ttl_seconds
        self._cache: Dict[str, tuple[Any, float]] = {}
    
    async def execute(self, *args, **kwargs) -> Any:
        now = time.time()
        
        if self.cache_key in self._cache:
            value, timestamp = self._cache[self.cache_key]
            if now - timestamp < self.cache_ttl_seconds:
                logger.warning(f"Returning cached result for key: {self.cache_key}")
                return value
        
        logger.error(f"No cached result available for key: {self.cache_key}")
        raise ValueError(f"No cached result available")
    
    def set_cache(self, value: Any):
        self._cache[self.cache_key] = (value, time.time())
        logger.debug(f"Cached value set for key: {self.cache_key}")


class DegradedServiceFallback(FallbackStrategy):
    def __init__(
        self,
        degraded_function: Callable,
        degrade_reason: str = "Service degraded"
    ):
        self.degraded_function = degraded_function
        self.degrade_reason = degrade_reason
    
    async def execute(self, *args, **kwargs) -> Any:
        logger.warning(f"Executing degraded service: {self.degrade_reason}")
        return await self.degraded_function(*args, **kwargs)


def create_degraded_fallback(
    degraded_func: Callable,
    reason: str = "Service degraded"
) -> Callable:
    strategy = DegradedServiceFallback(degraded_func, reason)
    return strategy.execute


def create_cached_fallback(
    cache_key: str,
    ttl_seconds: int = 300
) -> tuple[Callable, Callable]:
    strategy = CachedResultFallback(cache_key, ttl_seconds)
    return strategy.execute, strategy.set_cache
