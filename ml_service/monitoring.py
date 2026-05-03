"""
监控和资源管理模块
提供离线模型状态监控、错误重试、资源管理功能
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from functools import wraps
from typing import Any, Callable, Dict, List, Optional, Union
import asyncio
import os
import psutil
import threading
import time

from ml_service.logger import logger


class ModelStatus(Enum):
    NOT_LOADED = "not_loaded"
    LOADING = "loading"
    READY = "ready"
    ERROR = "error"
    DEGRADED = "degraded"
    UNLOADING = "unloading"


class ResourceType(Enum):
    MEMORY = "memory"
    CPU = "cpu"
    GPU = "gpu"
    DISK = "disk"
    NETWORK = "network"


@dataclass
class ModelMetrics:
    model_name: str
    model_version: str
    status: ModelStatus
    load_time_ms: float = 0.0
    memory_usage_bytes: int = 0
    inference_count: int = 0
    inference_time_ms: float = 0.0
    avg_inference_time_ms: float = 0.0
    error_count: int = 0
    last_error: Optional[str] = None
    last_error_time: Optional[datetime] = None
    last_inference_time: Optional[datetime] = None
    loaded_at: Optional[datetime] = None
    unloaded_at: Optional[datetime] = None


@dataclass
class ResourceMetrics:
    timestamp: datetime
    memory_percent: float
    memory_available_bytes: int
    memory_used_bytes: int
    cpu_percent: float
    cpu_count: int
    disk_usage_percent: float
    disk_available_bytes: int
    network_bytes_sent: int
    network_bytes_recv: int


@dataclass
class RetryPolicy:
    max_attempts: int = 3
    initial_delay_seconds: float = 1.0
    max_delay_seconds: float = 30.0
    backoff_multiplier: float = 2.0
    jitter: bool = True
    retry_on_exceptions: List[type] = field(default_factory=lambda: [
        TimeoutError,
        ConnectionError,
        OSError,
        RuntimeError
    ])
    stop_on_exceptions: List[type] = field(default_factory=lambda: [
        ValueError,
        TypeError,
        KeyError
    ])


class ModelLoadError(Exception):
    def __init__(self, model_name: str, reason: str, original_error: Optional[Exception] = None):
        self.model_name = model_name
        self.reason = reason
        self.original_error = original_error
        super().__init__(f"Failed to load model '{model_name}': {reason}")


class ModelUnloadError(Exception):
    pass


class ModelInferenceError(Exception):
    pass


class BaseResourceMonitor(ABC):
    @abstractmethod
    def get_metrics(self) -> ResourceMetrics:
        pass
    
    @abstractmethod
    def is_under_pressure(self, threshold_percent: float = 80.0) -> bool:
        pass


class SystemResourceMonitor(BaseResourceMonitor):
    def __init__(self, sample_interval_seconds: float = 1.0):
        self.sample_interval_seconds = sample_interval_seconds
        self._last_network_io = None
        self._lock = threading.Lock()
        
        logger.info("System resource monitor initialized")
    
    def get_metrics(self) -> ResourceMetrics:
        with self._lock:
            memory = psutil.virtual_memory()
            cpu_percent = psutil.cpu_percent(interval=self.sample_interval_seconds)
            disk = psutil.disk_usage('/')
            
            current_network = psutil.net_io_counters()
            if self._last_network_io:
                bytes_sent = current_network.bytes_sent - self._last_network_io.bytes_sent
                bytes_recv = current_network.bytes_recv - self._last_network_io.bytes_recv
            else:
                bytes_sent = current_network.bytes_sent
                bytes_recv = current_network.bytes_recv
            
            self._last_network_io = current_network
            
            return ResourceMetrics(
                timestamp=datetime.now(),
                memory_percent=memory.percent,
                memory_available_bytes=memory.available,
                memory_used_bytes=memory.used,
                cpu_percent=cpu_percent,
                cpu_count=psutil.cpu_count(),
                disk_usage_percent=disk.percent,
                disk_available_bytes=disk.free,
                network_bytes_sent=bytes_sent,
                network_bytes_recv=bytes_recv
            )
    
    def is_under_pressure(
        self,
        memory_threshold: float = 85.0,
        cpu_threshold: float = 90.0,
        disk_threshold: float = 90.0
    ) -> bool:
        metrics = self.get_metrics()
        
        if metrics.memory_percent >= memory_threshold:
            logger.warning(f"Memory pressure detected: {metrics.memory_percent:.1f}%")
            return True
        
        if metrics.cpu_percent >= cpu_threshold:
            logger.warning(f"CPU pressure detected: {metrics.cpu_percent:.1f}%")
            return True
        
        if metrics.disk_usage_percent >= disk_threshold:
            logger.warning(f"Disk pressure detected: {metrics.disk_usage_percent:.1f}%")
            return True
        
        return False


class OfflineModelManager:
    def __init__(self, model_path: str, max_model_size_mb: int = 100):
        self.model_path = model_path
        self.max_model_size_mb = max_model_size_mb
        
        self._models: Dict[str, ModelMetrics] = {}
        self._model_data: Dict[str, Any] = {}
        
        self._resource_monitor = SystemResourceMonitor()
        self._retry_policy = RetryPolicy()
        
        self._lock = threading.Lock()
        
        os.makedirs(model_path, exist_ok=True)
        
        logger.info(f"Offline model manager initialized, path: {model_path}, max size: {max_model_size_mb} MB")
    
    def _get_model_file_path(self, model_name: str) -> str:
        return os.path.join(self.model_path, f"{model_name}.model")
    
    def _get_model_size_mb(self, model_name: str) -> float:
        file_path = self._get_model_file_path(model_name)
        if os.path.exists(file_path):
            return os.path.getsize(file_path) / (1024 * 1024)
        return 0.0
    
    def _check_model_size(self, model_name: str) -> bool:
        size_mb = self._get_model_size_mb(model_name)
        if size_mb > self.max_model_size_mb:
            logger.error(
                f"Model '{model_name}' exceeds size limit: {size_mb:.2f} MB > {self.max_model_size_mb} MB"
            )
            return False
        return True
    
    async def load_model(
        self,
        model_name: str,
        model_version: str = "1.0",
        loader_function: Optional[Callable] = None
    ) -> bool:
        with self._lock:
            if model_name in self._models:
                metrics = self._models[model_name]
                if metrics.status == ModelStatus.READY:
                    logger.info(f"Model '{model_name}' is already loaded")
                    return True
                elif metrics.status == ModelStatus.LOADING:
                    logger.warning(f"Model '{model_name}' is currently loading")
                    return False
            
            self._models[model_name] = ModelMetrics(
                model_name=model_name,
                model_version=model_version,
                status=ModelStatus.LOADING
            )
        
        logger.info(f"Loading model: {model_name} (version: {model_version})")
        
        start_time = time.time()
        attempts = 0
        last_error = None
        
        while attempts < self._retry_policy.max_attempts:
            try:
                await self._load_model_internal(model_name, loader_function)
                
                load_time_ms = (time.time() - start_time) * 1000
                
                with self._lock:
                    if model_name in self._models:
                        metrics = self._models[model_name]
                        metrics.status = ModelStatus.READY
                        metrics.load_time_ms = load_time_ms
                        metrics.loaded_at = datetime.now()
                        
                        try:
                            import sys
                            if model_name in self._model_data:
                                metrics.memory_usage_bytes = sys.getsizeof(self._model_data[model_name])
                        except Exception:
                            pass
                
                logger.info(
                    f"Model '{model_name}' loaded successfully in {load_time_ms:.2f}ms"
                )
                return True
                
            except Exception as e:
                last_error = e
                attempts += 1
                
                if attempts < self._retry_policy.max_attempts:
                    delay = self._calculate_delay(attempts)
                    logger.warning(
                        f"Failed to load model '{model_name}' (attempt {attempts}/{self._retry_policy.max_attempts}): {e}. "
                        f"Retrying in {delay:.2f}s..."
                    )
                    await asyncio.sleep(delay)
        
        with self._lock:
            if model_name in self._models:
                metrics = self._models[model_name]
                metrics.status = ModelStatus.ERROR
                metrics.last_error = str(last_error)
                metrics.last_error_time = datetime.now()
                metrics.error_count += 1
        
        logger.error(
            f"Failed to load model '{model_name}' after {attempts} attempts: {last_error}"
        )
        return False
    
    async def _load_model_internal(self, model_name: str, loader_function: Optional[Callable]):
        file_path = self._get_model_file_path(model_name)
        
        if not os.path.exists(file_path):
            raise ModelLoadError(
                model_name=model_name,
                reason=f"Model file not found: {file_path}"
            )
        
        if not self._check_model_size(model_name):
            raise ModelLoadError(
                model_name=model_name,
                reason=f"Model exceeds maximum allowed size of {self.max_model_size_mb} MB"
            )
        
        if self._resource_monitor.is_under_pressure():
            raise ModelLoadError(
                model_name=model_name,
                reason="System resources are under pressure, cannot load model"
            )
        
        if loader_function:
            self._model_data[model_name] = await loader_function(file_path)
        else:
            self._model_data[model_name] = self._default_loader(file_path)
    
    def _default_loader(self, file_path: str) -> Any:
        import json
        
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def _calculate_delay(self, attempt: int) -> float:
        policy = self._retry_policy
        delay = policy.initial_delay_seconds * (policy.backoff_multiplier ** (attempt - 1))
        
        if policy.jitter:
            import random
            delay = delay * (0.5 + random.random())
        
        return min(delay, policy.max_delay_seconds)
    
    async def unload_model(self, model_name: str) -> bool:
        with self._lock:
            if model_name not in self._models:
                logger.warning(f"Model '{model_name}' is not loaded")
                return False
            
            metrics = self._models[model_name]
            metrics.status = ModelStatus.UNLOADING
        
        logger.info(f"Unloading model: {model_name}")
        
        try:
            if model_name in self._model_data:
                del self._model_data[model_name]
            
            import gc
            gc.collect()
            
            with self._lock:
                if model_name in self._models:
                    metrics = self._models[model_name]
                    metrics.status = ModelStatus.NOT_LOADED
                    metrics.unloaded_at = datetime.now()
                    metrics.memory_usage_bytes = 0
            
            logger.info(f"Model '{model_name}' unloaded successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to unload model '{model_name}': {e}")
            
            with self._lock:
                if model_name in self._models:
                    metrics = self._models[model_name]
                    metrics.status = ModelStatus.ERROR
                    metrics.last_error = str(e)
                    metrics.last_error_time = datetime.now()
            
            return False
    
    def is_model_ready(self, model_name: str) -> bool:
        with self._lock:
            if model_name not in self._models:
                return False
            return self._models[model_name].status == ModelStatus.READY
    
    def get_model_status(self, model_name: str) -> Optional[ModelMetrics]:
        with self._lock:
            if model_name not in self._models:
                return None
            return self._models[model_name]
    
    def get_all_model_statuses(self) -> Dict[str, ModelMetrics]:
        with self._lock:
            return {name: metrics for name, metrics in self._models.items()}
    
    async def run_inference(
        self,
        model_name: str,
        inference_function: Callable,
        *args,
        **kwargs
    ) -> Any:
        if not self.is_model_ready(model_name):
            raise ModelInferenceError(f"Model '{model_name}' is not ready")
        
        start_time = time.time()
        
        try:
            result = await inference_function(*args, **kwargs)
            
            inference_time_ms = (time.time() - start_time) * 1000
            
            with self._lock:
                if model_name in self._models:
                    metrics = self._models[model_name]
                    metrics.inference_count += 1
                    metrics.inference_time_ms += inference_time_ms
                    metrics.avg_inference_time_ms = (
                        metrics.inference_time_ms / metrics.inference_count
                    )
                    metrics.last_inference_time = datetime.now()
            
            return result
            
        except Exception as e:
            with self._lock:
                if model_name in self._models:
                    metrics = self._models[model_name]
                    metrics.error_count += 1
                    metrics.last_error = str(e)
                    metrics.last_error_time = datetime.now()
            
            logger.error(f"Inference failed for model '{model_name}': {e}")
            raise ModelInferenceError(f"Inference failed: {e}") from e
    
    def get_resource_metrics(self) -> ResourceMetrics:
        return self._resource_monitor.get_metrics()
    
    def get_health_status(self) -> Dict[str, Any]:
        resource_metrics = self._resource_monitor.get_metrics()
        
        model_statuses = {}
        for name, metrics in self.get_all_model_statuses().items():
            model_statuses[name] = {
                "status": metrics.status.value,
                "version": metrics.model_version,
                "inference_count": metrics.inference_count,
                "avg_inference_time_ms": metrics.avg_inference_time_ms,
                "error_count": metrics.error_count,
                "loaded_at": metrics.loaded_at.isoformat() if metrics.loaded_at else None,
                "memory_usage_mb": metrics.memory_usage_bytes / (1024 * 1024)
            }
        
        return {
            "timestamp": datetime.now().isoformat(),
            "resource_status": {
                "memory_percent": resource_metrics.memory_percent,
                "memory_available_gb": resource_metrics.memory_available_bytes / (1024 ** 3),
                "cpu_percent": resource_metrics.cpu_percent,
                "disk_usage_percent": resource_metrics.disk_usage_percent
            },
            "model_statuses": model_statuses,
            "is_healthy": (
                resource_metrics.memory_percent < 85 and
                resource_metrics.cpu_percent < 90 and
                all(
                    m.status in [ModelStatus.READY, ModelStatus.NOT_LOADED]
                    for m in self._models.values()
                )
            )
        }


class HealthCheckManager:
    def __init__(self, model_manager: OfflineModelManager):
        self.model_manager = model_manager
        self._checks: Dict[str, Callable] = {}
        
        self._register_default_checks()
        
        logger.info("Health check manager initialized")
    
    def _register_default_checks(self):
        self.register_check("resource", self._check_resources)
        self.register_check("models", self._check_models)
        self.register_check("disk", self._check_disk)
    
    def register_check(self, name: str, check_function: Callable):
        self._checks[name] = check_function
        logger.debug(f"Registered health check: {name}")
    
    def unregister_check(self, name: str):
        if name in self._checks:
            del self._checks[name]
            logger.debug(f"Unregistered health check: {name}")
    
    async def _check_resources(self) -> Dict[str, Any]:
        metrics = self.model_manager.get_resource_metrics()
        
        is_healthy = (
            metrics.memory_percent < 85 and
            metrics.cpu_percent < 90
        )
        
        return {
            "healthy": is_healthy,
            "details": {
                "memory_percent": metrics.memory_percent,
                "memory_threshold": 85.0,
                "cpu_percent": metrics.cpu_percent,
                "cpu_threshold": 90.0
            }
        }
    
    async def _check_models(self) -> Dict[str, Any]:
        model_statuses = self.model_manager.get_all_model_statuses()
        
        loaded_models = [
            m for m in model_statuses.values()
            if m.status != ModelStatus.NOT_LOADED
        ]
        
        all_ready = all(m.status == ModelStatus.READY for m in loaded_models)
        
        errors = []
        for name, metrics in model_statuses.items():
            if metrics.status == ModelStatus.ERROR:
                errors.append({
                    "model": name,
                    "last_error": metrics.last_error,
                    "last_error_time": metrics.last_error_time.isoformat() if metrics.last_error_time else None
                })
        
        return {
            "healthy": all_ready,
            "details": {
                "total_models": len(model_statuses),
                "loaded_models": len(loaded_models),
                "ready_models": sum(1 for m in model_statuses.values() if m.status == ModelStatus.READY),
                "errors": errors
            }
        }
    
    async def _check_disk(self) -> Dict[str, Any]:
        metrics = self.model_manager.get_resource_metrics()
        
        is_healthy = metrics.disk_usage_percent < 90
        
        return {
            "healthy": is_healthy,
            "details": {
                "disk_usage_percent": metrics.disk_usage_percent,
                "disk_available_gb": metrics.disk_available_bytes / (1024 ** 3),
                "threshold": 90.0
            }
        }
    
    async def run_all_checks(self) -> Dict[str, Any]:
        results = {}
        all_healthy = True
        
        for name, check_func in self._checks.items():
            try:
                result = await check_func()
                results[name] = result
                
                if not result.get("healthy", True):
                    all_healthy = False
                    
            except Exception as e:
                logger.error(f"Health check '{name}' failed: {e}")
                results[name] = {
                    "healthy": False,
                    "error": str(e)
                }
                all_healthy = False
        
        return {
            "timestamp": datetime.now().isoformat(),
            "healthy": all_healthy,
            "checks": results
        }
    
    async def run_check(self, name: str) -> Dict[str, Any]:
        if name not in self._checks:
            raise ValueError(f"Unknown health check: {name}")
        
        try:
            result = await self._checks[name]()
            return {
                "timestamp": datetime.now().isoformat(),
                "check": name,
                **result
            }
        except Exception as e:
            logger.error(f"Health check '{name}' failed: {e}")
            return {
                "timestamp": datetime.now().isoformat(),
                "check": name,
                "healthy": False,
                "error": str(e)
            }


model_manager: Optional[OfflineModelManager] = None
health_check_manager: Optional[HealthCheckManager] = None


def init_model_manager(model_path: str, max_model_size_mb: int = 100):
    global model_manager, health_check_manager
    
    model_manager = OfflineModelManager(
        model_path=model_path,
        max_model_size_mb=max_model_size_mb
    )
    
    health_check_manager = HealthCheckManager(model_manager)
    
    logger.info(f"Model manager initialized with path: {model_path}")


def get_model_manager() -> OfflineModelManager:
    if model_manager is None:
        raise RuntimeError("Model manager not initialized. Call init_model_manager() first.")
    return model_manager


def get_health_check_manager() -> HealthCheckManager:
    if health_check_manager is None:
        raise RuntimeError("Health check manager not initialized.")
    return health_check_manager
