"""
Circuit breaker and retry module for resilient operations
熔断和重试模块
"""

import asyncio
import functools
import inspect
import random
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Callable, Deque, Dict, List, Optional, Set, Tuple, Type, Union

from ml_service.config import settings
from ml_service.logger import logger


class CircuitState(Enum):
    """
    Circuit breaker states
    """
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class CircuitBreakerMetrics:
    """
    Metrics for circuit breaker
    """
    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    slow_requests: int = 0
    consecutive_failures: int = 0
    consecutive_successes: int = 0
    last_failure_time: Optional[datetime] = None
    last_success_time: Optional[datetime] = None
    state_changes: int = 0
    last_state_change: Optional[datetime] = None
    
    def record_success(self, duration_ms: float) -> None:
        """
        Record a successful request
        """
        self.total_requests += 1
        self.successful_requests += 1
        self.consecutive_successes += 1
        self.consecutive_failures = 0
        self.last_success_time = datetime.now()
        
        slow_threshold_ms = getattr(settings, 'CIRCUIT_BREAKER_SLOW_REQUEST_THRESHOLD_MS', 1000)
        if duration_ms > slow_threshold_ms:
            self.slow_requests += 1
    
    def record_failure(self) -> None:
        """
        Record a failed request
        """
        self.total_requests += 1
        self.failed_requests += 1
        self.consecutive_failures += 1
        self.consecutive_successes = 0
        self.last_failure_time = datetime.now()
    
    def record_state_change(self) -> None:
        """
        Record a state change
        """
        self.state_changes += 1
        self.last_state_change = datetime.now()
    
    def get_error_rate(self) -> float:
        """
        Get current error rate
        
        Returns:
            Error rate as a float (0.0 to 1.0)
        """
        if self.total_requests == 0:
            return 0.0
        
        return self.failed_requests / self.total_requests
    
    def get_slow_rate(self) -> float:
        """
        Get current slow request rate
        
        Returns:
            Slow rate as a float (0.0 to 1.0)
        """
        if self.total_requests == 0:
            return 0.0
        
        return self.slow_requests / self.total_requests


class CircuitBreaker:
    """
    Circuit breaker implementation
    """
    
    def __init__(
        self,
        name: str,
        failure_threshold: int = None,
        timeout_ms: int = None,
        max_half_open_requests: int = None,
        min_requests: int = None,
        failure_rate_threshold: float = None,
        slow_request_rate_threshold: float = None,
        skip_func: Optional[Callable[[Exception], bool]] = None,
        fallback: Optional[Callable[..., Any]] = None
    ):
        self.name = name
        
        self.failure_threshold = failure_threshold or getattr(
            settings, 'CIRCUIT_BREAKER_FAILURE_THRESHOLD', 5
        )
        self.timeout_ms = timeout_ms or getattr(
            settings, 'CIRCUIT_BREAKER_TIMEOUT_MS', 30000
        )
        self.max_half_open_requests = max_half_open_requests or getattr(
            settings, 'CIRCUIT_BREAKER_MAX_HALF_OPEN_REQUESTS', 1
        )
        self.min_requests = min_requests or getattr(
            settings, 'CIRCUIT_BREAKER_MIN_REQUESTS', 10
        )
        self.failure_rate_threshold = failure_rate_threshold or getattr(
            settings, 'CIRCUIT_BREAKER_FAILURE_RATE_THRESHOLD', 0.5
        )
        self.slow_request_rate_threshold = slow_request_rate_threshold or getattr(
            settings, 'CIRCUIT_BREAKER_SLOW_REQUEST_RATE_THRESHOLD', 0.8
        )
        
        self.skip_func = skip_func
        self.fallback = fallback
        
        self._state: CircuitState = CircuitState.CLOSED
        self._metrics: CircuitBreakerMetrics = CircuitBreakerMetrics()
        self._open_time: Optional[datetime] = None
        self._half_open_requests: int = 0
        self._lock: threading.Lock = threading.Lock()
    
    @property
    def state(self) -> CircuitState:
        return self._state
    
    @property
    def metrics(self) -> CircuitBreakerMetrics:
        return self._metrics
    
    def _check_should_open(self) -> bool:
        """
        Check if circuit should open based on failure conditions
        
        Returns:
            True if should open, False otherwise
        """
        if self._metrics.consecutive_failures >= self.failure_threshold:
            return True
        
        if self._metrics.total_requests >= self.min_requests:
            error_rate = self._metrics.get_error_rate()
            if error_rate >= self.failure_rate_threshold:
                return True
            
            slow_rate = self._metrics.get_slow_rate()
            if slow_rate >= self.slow_request_rate_threshold:
                return True
        
        return False
    
    def _check_should_close(self) -> bool:
        """
        Check if circuit should close from half-open state
        
        Returns:
            True if should close, False otherwise
        """
        return (
            self._metrics.consecutive_successes >= self.max_half_open_requests
            and self._metrics.get_error_rate() < self.failure_rate_threshold
        )
    
    def _open(self) -> None:
        """
        Open the circuit
        """
        with self._lock:
            if self._state != CircuitState.OPEN:
                self._state = CircuitState.OPEN
                self._open_time = datetime.now()
                self._metrics.record_state_change()
                logger.warning(f"Circuit '{self.name}' OPENED after {self._metrics.consecutive_failures} failures")
    
    def _close(self) -> None:
        """
        Close the circuit
        """
        with self._lock:
            if self._state != CircuitState.CLOSED:
                self._state = CircuitState.CLOSED
                self._metrics.record_state_change()
                logger.info(f"Circuit '{self.name}' CLOSED after {self._metrics.consecutive_successes} successes")
    
    def _half_open(self) -> None:
        """
        Set circuit to half-open state
        """
        with self._lock:
            if self._state != CircuitState.HALF_OPEN:
                self._state = CircuitState.HALF_OPEN
                self._half_open_requests = 0
                self._metrics.record_state_change()
                logger.info(f"Circuit '{self.name}' transitioned to HALF-OPEN")
    
    def _maybe_transition(self) -> None:
        """
        Check and perform state transitions
        """
        if self._state == CircuitState.OPEN:
            if self._open_time:
                elapsed_ms = (datetime.now() - self._open_time).total_seconds() * 1000
                if elapsed_ms >= self.timeout_ms:
                    self._half_open()
        
        elif self._state == CircuitState.HALF_OPEN:
            if self._check_should_close():
                self._close()
        
        elif self._state == CircuitState.CLOSED:
            if self._check_should_open():
                self._open()
    
    def can_execute(self) -> bool:
        """
        Check if execution is allowed
        
        Returns:
            True if allowed, False otherwise
        """
        self._maybe_transition()
        
        if self._state == CircuitState.OPEN:
            return False
        
        if self._state == CircuitState.HALF_OPEN:
            with self._lock:
                if self._half_open_requests >= self.max_half_open_requests:
                    return False
                self._half_open_requests += 1
        
        return True
    
    def record_success(self, duration_ms: float) -> None:
        """
        Record successful execution
        """
        self._metrics.record_success(duration_ms)
        self._maybe_transition()
    
    def record_failure(self, exception: Exception) -> None:
        """
        Record failed execution
        
        Args:
            exception: The exception that caused the failure
        """
        if self.skip_func and self.skip_func(exception):
            return
        
        self._metrics.record_failure()
        self._maybe_transition()
    
    def execute(self, func: Callable[..., Any], *args, **kwargs) -> Any:
        """
        Execute a function with circuit breaker protection
        
        Args:
            func: Function to execute
            *args: Positional arguments
            **kwargs: Keyword arguments
            
        Returns:
            Function result
            
        Raises:
            Exception: If circuit is open or function raises exception
        """
        if not self.can_execute():
            if self.fallback:
                logger.warning(f"Circuit '{self.name}' is open, using fallback")
                return self.fallback(*args, **kwargs)
            
            raise CircuitBreakerOpenError(
                f"Circuit '{self.name}' is open. Last error: {self._metrics.last_failure_time}"
            )
        
        start_time = time.perf_counter()
        
        try:
            result = func(*args, **kwargs)
            duration_ms = (time.perf_counter() - start_time) * 1000
            self.record_success(duration_ms)
            return result
            
        except Exception as e:
            self.record_failure(e)
            
            if self.fallback:
                logger.warning(f"Execution failed, using fallback: {str(e)}")
                return self.fallback(*args, **kwargs)
            
            raise
    
    async def execute_async(self, func: Callable[..., Any], *args, **kwargs) -> Any:
        """
        Execute an async function with circuit breaker protection
        
        Args:
            func: Async function to execute
            *args: Positional arguments
            **kwargs: Keyword arguments
            
        Returns:
            Function result
            
        Raises:
            Exception: If circuit is open or function raises exception
        """
        if not self.can_execute():
            if self.fallback:
                logger.warning(f"Circuit '{self.name}' is open, using fallback")
                if inspect.iscoroutinefunction(self.fallback):
                    return await self.fallback(*args, **kwargs)
                return self.fallback(*args, **kwargs)
            
            raise CircuitBreakerOpenError(
                f"Circuit '{self.name}' is open. Last error: {self._metrics.last_failure_time}"
            )
        
        start_time = time.perf_counter()
        
        try:
            if inspect.iscoroutinefunction(func):
                result = await func(*args, **kwargs)
            else:
                result = func(*args, **kwargs)
            
            duration_ms = (time.perf_counter() - start_time) * 1000
            self.record_success(duration_ms)
            return result
            
        except Exception as e:
            self.record_failure(e)
            
            if self.fallback:
                logger.warning(f"Execution failed, using fallback: {str(e)}")
                if inspect.iscoroutinefunction(self.fallback):
                    return await self.fallback(*args, **kwargs)
                return self.fallback(*args, **kwargs)
            
            raise


class CircuitBreakerOpenError(Exception):
    """
    Exception raised when circuit breaker is open
    """
    pass


_retry_exceptions: Set[Type[Exception]] = {
    ConnectionError,
    TimeoutError,
    OSError,
    asyncio.TimeoutError,
}


def get_default_retry_config() -> Dict[str, Any]:
    """
    Get default retry configuration from settings
    
    Returns:
        Default retry config dictionary
    """
    return {
        'max_attempts': getattr(settings, 'RETRY_MAX_ATTEMPTS', 3),
        'initial_delay_ms': getattr(settings, 'RETRY_INITIAL_DELAY_MS', 100),
        'max_delay_ms': getattr(settings, 'RETRY_MAX_DELAY_MS', 5000),
        'multiplier': getattr(settings, 'RETRY_MULTIPLIER', 2.0),
        'exponential': getattr(settings, 'RETRY_EXPONENTIAL_ENABLED', True),
        'jitter': getattr(settings, 'RETRY_JITTER_ENABLED', True),
        'retry_on': _retry_exceptions.copy()
    }


def add_retry_exception(exception_type: Type[Exception]) -> None:
    """
    Add an exception type to the default retry list
    
    Args:
        exception_type: Exception type to add
    """
    _retry_exceptions.add(exception_type)


def remove_retry_exception(exception_type: Type[Exception]) -> None:
    """
    Remove an exception type from the default retry list
    
    Args:
        exception_type: Exception type to remove
    """
    _retry_exceptions.discard(exception_type)


def calculate_retry_delay(
    attempt: int,
    initial_delay_ms: float,
    max_delay_ms: float,
    multiplier: float,
    exponential: bool = True,
    jitter: bool = True
) -> float:
    """
    Calculate retry delay using exponential backoff
    
    Args:
        attempt: Current attempt number (starts at 0)
        initial_delay_ms: Initial delay in milliseconds
        max_delay_ms: Maximum delay in milliseconds
        multiplier: Delay multiplier for each attempt
        exponential: Whether to use exponential backoff
        jitter: Whether to add random jitter
        
    Returns:
        Delay in milliseconds
    """
    if exponential:
        delay = initial_delay_ms * (multiplier ** attempt)
    else:
        delay = initial_delay_ms * (attempt + 1)
    
    delay = min(delay, max_delay_ms)
    
    if jitter:
        jitter_amount = random.uniform(0, delay * 0.1)
        delay += jitter_amount
    
    return delay


def retry_with_config(
    max_attempts: int = None,
    initial_delay_ms: float = None,
    max_delay_ms: float = None,
    multiplier: float = None,
    exponential: bool = None,
    jitter: bool = None,
    retry_on: Optional[Set[Type[Exception]]] = None,
    fallback: Optional[Callable[..., Any]] = None
):
    """
    Decorator for retry with configurable parameters
    
    Args:
        max_attempts: Maximum number of attempts
        initial_delay_ms: Initial delay in milliseconds
        max_delay_ms: Maximum delay in milliseconds
        multiplier: Delay multiplier
        exponential: Use exponential backoff
        jitter: Add random jitter
        retry_on: Set of exception types to retry on
        fallback: Fallback function to call on final failure
    
    Returns:
        Decorator function
    """
    default_config = get_default_retry_config()
    
    max_attempts = max_attempts or default_config['max_attempts']
    initial_delay_ms = initial_delay_ms or default_config['initial_delay_ms']
    max_delay_ms = max_delay_ms or default_config['max_delay_ms']
    multiplier = multiplier or default_config['multiplier']
    exponential = exponential if exponential is not None else default_config['exponential']
    jitter = jitter if jitter is not None else default_config['jitter']
    retry_on = retry_on or default_config['retry_on']
    
    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        
        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs) -> Any:
            last_exception: Optional[Exception] = None
            
            for attempt in range(max_attempts):
                try:
                    return await func(*args, **kwargs)
                    
                except tuple(retry_on) as e:
                    last_exception = e
                    
                    if attempt < max_attempts - 1:
                        delay_ms = calculate_retry_delay(
                            attempt,
                            initial_delay_ms,
                            max_delay_ms,
                            multiplier,
                            exponential,
                            jitter
                        )
                        delay_sec = delay_ms / 1000.0
                        
                        logger.warning(
                            f"Attempt {attempt + 1}/{max_attempts} failed for {func.__name__}, "
                            f"retrying in {delay_ms:.2f}ms. Error: {str(e)}"
                        )
                        
                        await asyncio.sleep(delay_sec)
                    else:
                        logger.error(
                            f"All {max_attempts} attempts failed for {func.__name__}. "
                            f"Last error: {str(e)}"
                        )
            
            if fallback:
                logger.warning(f"Using fallback for {func.__name__}")
                if inspect.iscoroutinefunction(fallback):
                    return await fallback(*args, **kwargs)
                return fallback(*args, **kwargs)
            
            if last_exception:
                raise last_exception
            
            raise Exception(f"Retry failed without exception")
        
        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs) -> Any:
            last_exception: Optional[Exception] = None
            
            for attempt in range(max_attempts):
                try:
                    return func(*args, **kwargs)
                    
                except tuple(retry_on) as e:
                    last_exception = e
                    
                    if attempt < max_attempts - 1:
                        delay_ms = calculate_retry_delay(
                            attempt,
                            initial_delay_ms,
                            max_delay_ms,
                            multiplier,
                            exponential,
                            jitter
                        )
                        delay_sec = delay_ms / 1000.0
                        
                        logger.warning(
                            f"Attempt {attempt + 1}/{max_attempts} failed for {func.__name__}, "
                            f"retrying in {delay_ms:.2f}ms. Error: {str(e)}"
                        )
                        
                        time.sleep(delay_sec)
                    else:
                        logger.error(
                            f"All {max_attempts} attempts failed for {func.__name__}. "
                            f"Last error: {str(e)}"
                        )
            
            if fallback:
                logger.warning(f"Using fallback for {func.__name__}")
                return fallback(*args, **kwargs)
            
            if last_exception:
                raise last_exception
            
            raise Exception(f"Retry failed without exception")
        
        if inspect.iscoroutinefunction(func):
            return async_wrapper
        else:
            return sync_wrapper
    
    return decorator


_circuit_breakers: Dict[str, CircuitBreaker] = {}
_circuit_lock: threading.Lock = threading.Lock()


def get_circuit_breaker(
    name: str,
    **kwargs
) -> CircuitBreaker:
    """
    Get or create a circuit breaker
    
    Args:
        name: Circuit breaker name
        **kwargs: Additional configuration
        
    Returns:
        CircuitBreaker instance
    """
    with _circuit_lock:
        if name not in _circuit_breakers:
            _circuit_breakers[name] = CircuitBreaker(name=name, **kwargs)
        
        return _circuit_breakers[name]


def get_all_circuit_breakers() -> Dict[str, CircuitBreaker]:
    """
    Get all registered circuit breakers
    
    Returns:
        Dictionary of circuit breakers
    """
    with _circuit_lock:
        return dict(_circuit_breakers)


def reset_circuit_breaker(name: str) -> None:
    """
    Reset a circuit breaker to closed state
    
    Args:
        name: Circuit breaker name
    """
    with _circuit_lock:
        if name in _circuit_breakers:
            cb = _circuit_breakers[name]
            cb._close()
            cb._metrics = CircuitBreakerMetrics()
            cb._open_time = None
            cb._half_open_requests = 0
            logger.info(f"Circuit breaker '{name}' reset")


def init_circuit_breaker() -> None:
    """
    Initialize circuit breaker system
    """
    logger.info("Circuit breaker system initialized")


def execute_with_circuit_breaker(
    name: str,
    func: Callable[..., Any],
    *args,
    fallback: Optional[Callable[..., Any]] = None,
    **kwargs
) -> Any:
    """
    Execute a function with circuit breaker protection
    
    Args:
        name: Circuit breaker name
        func: Function to execute
        *args: Positional arguments
        fallback: Fallback function
        **kwargs: Keyword arguments
        
    Returns:
        Function result
    """
    cb = get_circuit_breaker(name)
    
    if fallback:
        original_fallback = cb.fallback
        try:
            cb.fallback = fallback
            return cb.execute(func, *args, **kwargs)
        finally:
            cb.fallback = original_fallback
    
    return cb.execute(func, *args, **kwargs)


async def execute_with_circuit_breaker_async(
    name: str,
    func: Callable[..., Any],
    *args,
    fallback: Optional[Callable[..., Any]] = None,
    **kwargs
) -> Any:
    """
    Execute an async function with circuit breaker protection
    
    Args:
        name: Circuit breaker name
        func: Async function to execute
        *args: Positional arguments
        fallback: Fallback function
        **kwargs: Keyword arguments
        
    Returns:
        Function result
    """
    cb = get_circuit_breaker(name)
    
    if fallback:
        original_fallback = cb.fallback
        try:
            cb.fallback = fallback
            return await cb.execute_async(func, *args, **kwargs)
        finally:
            cb.fallback = original_fallback
    
    return await cb.execute_async(func, *args, **kwargs)


def with_circuit_breaker(
    name: str,
    **kwargs
):
    """
    Decorator for circuit breaker protection
    
    Args:
        name: Circuit breaker name
        **kwargs: Additional circuit breaker configuration
        
    Returns:
        Decorator function
    """
    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        
        @functools.wraps(func)
        async def async_wrapper(*args, **func_kwargs) -> Any:
            return await execute_with_circuit_breaker_async(
                name, func, *args, **func_kwargs
            )
        
        @functools.wraps(func)
        def sync_wrapper(*args, **func_kwargs) -> Any:
            return execute_with_circuit_breaker(
                name, func, *args, **func_kwargs
            )
        
        if inspect.iscoroutinefunction(func):
            return async_wrapper
        else:
            return sync_wrapper
    
    return decorator
