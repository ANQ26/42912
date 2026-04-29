"""
轻量化离线推理引擎
支持模型量化、终端离线运行
增强版本：添加状态监控、错误重试和资源管理
"""

import gc
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple, Type
import json
import numpy as np
import os

from ml_service.config import settings
from ml_service.logger import logger, Timer


class ModelFormat(Enum):
    ONNX = "onnx"
    TORCHSCRIPT = "torchscript"
    TFLITE = "tflite"
    CUSTOM = "custom"


class EngineHealthStatus(Enum):
    """
    引擎健康状态枚举
    """
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"
    UNLOADED = "unloaded"


@dataclass
class EngineMetrics:
    """
    引擎运行时指标
    """
    total_inferences: int = 0
    successful_inferences: int = 0
    failed_inferences: int = 0
    consecutive_errors: int = 0
    last_inference_time: Optional[datetime] = None
    last_error: Optional[str] = None
    last_error_time: Optional[datetime] = None
    avg_inference_time_ms: float = 0.0
    memory_usage_mb: float = 0.0
    model_load_time_ms: float = 0.0


@dataclass
class RetryConfig:
    """
    重试配置
    """
    max_attempts: int = 3
    initial_delay_ms: float = 100.0
    max_delay_ms: float = 5000.0
    multiplier: float = 2.0
    exponential: bool = True
    jitter: bool = True
    retry_on: Tuple[Type[Exception], ...] = (
        ConnectionError,
        TimeoutError,
        OSError,
        IOError,
        ValueError
    )


@dataclass
class LightweightModel:
    name: str
    version: str
    format: ModelFormat
    model_data: bytes
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)
    size_bytes: int = 0
    is_quantized: bool = False
    
    def get_size_mb(self) -> float:
        return self.size_bytes / (1024 * 1024)


class BaseQuantizer(ABC):
    @abstractmethod
    def quantize(self, model_data: Any) -> LightweightModel:
        pass
    
    @abstractmethod
    def dequantize(self, model: LightweightModel) -> Any:
        pass


class SimpleQuantizer(BaseQuantizer):
    def __init__(self, bits: int = 8):
        self.bits = bits
        self.quant_range = 2 ** bits - 1
        
        logger.info(f"Simple Quantizer initialized: {bits}-bit")
    
    def quantize(self, model_data: Any) -> LightweightModel:
        if isinstance(model_data, np.ndarray):
            return self._quantize_array(model_data)
        elif isinstance(model_data, dict):
            return self._quantize_dict(model_data)
        else:
            raise ValueError(f"Unsupported model data type: {type(model_data)}")
    
    def _quantize_array(self, arr: np.ndarray) -> LightweightModel:
        min_val = arr.min()
        max_val = arr.max()
        
        scale = (max_val - min_val) / self.quant_range
        zero_point = int(-min_val / scale) if scale > 0 else 0
        
        quantized = np.clip(
            np.round(arr / scale + zero_point),
            0,
            self.quant_range
        ).astype(np.uint8)
        
        metadata = {
            "original_dtype": str(arr.dtype),
            "original_shape": list(arr.shape),
            "scale": float(scale),
            "zero_point": zero_point,
            "min_val": float(min_val),
            "max_val": float(max_val),
            "bits": self.bits
        }
        
        model_bytes = quantized.tobytes()
        
        return LightweightModel(
            name="quantized_array",
            version="1.0",
            format=ModelFormat.CUSTOM,
            model_data=model_bytes,
            metadata=metadata,
            size_bytes=len(model_bytes),
            is_quantized=True
        )
    
    def _quantize_dict(self, model_dict: Dict[str, Any]) -> LightweightModel:
        quantized_dict = {}
        metadata = {}
        
        for key, value in model_dict.items():
            if isinstance(value, np.ndarray):
                min_val = value.min()
                max_val = value.max()
                scale = (max_val - min_val) / self.quant_range
                zero_point = int(-min_val / scale) if scale > 0 else 0
                
                quantized = np.clip(
                    np.round(value / scale + zero_point),
                    0,
                    self.quant_range
                ).astype(np.uint8)
                
                quantized_dict[key] = quantized.tobytes()
                metadata[key] = {
                    "dtype": str(value.dtype),
                    "shape": list(value.shape),
                    "scale": float(scale),
                    "zero_point": zero_point,
                    "min_val": float(min_val),
                    "max_val": float(max_val)
                }
            else:
                quantized_dict[key] = value
        
        combined_data = json.dumps({
            "quantized": quantized_dict,
            "metadata": metadata
        }).encode("utf-8")
        
        return LightweightModel(
            name="quantized_dict",
            version="1.0",
            format=ModelFormat.CUSTOM,
            model_data=combined_data,
            metadata={"bits": self.bits},
            size_bytes=len(combined_data),
            is_quantized=True
        )
    
    def dequantize(self, model: LightweightModel) -> Any:
        if model.format != ModelFormat.CUSTOM:
            raise ValueError(f"Unsupported model format: {model.format}")
        
        data = json.loads(model.model_data.decode("utf-8"))
        quantized = data.get("quantized", {})
        metadata = data.get("metadata", {})
        
        result = {}
        for key, value in quantized.items():
            if key in metadata and isinstance(value, str):
                meta = metadata[key]
                
                arr_bytes = value.encode("latin-1") if isinstance(value, str) else value
                quantized_arr = np.frombuffer(arr_bytes, dtype=np.uint8)
                quantized_arr = quantized_arr.reshape(meta["shape"])
                
                scale = meta["scale"]
                zero_point = meta["zero_point"]
                
                dequantized = (quantized_arr.astype(np.float32) - zero_point) * scale
                result[key] = dequantized.astype(meta["dtype"])
            else:
                result[key] = value
        
        return result


class OfflineRecommendationEngine:
    """
    增强版离线推荐引擎
    包含状态监控、错误重试和资源管理
    """
    
    def __init__(self, model_path: Optional[str] = None):
        self.model_path = model_path or settings.OFFLINE_MODEL_PATH
        self.quantizer = SimpleQuantizer(bits=8)
        
        self.user_embeddings: Dict[str, np.ndarray] = {}
        self.item_embeddings: Dict[str, np.ndarray] = {}
        self.user_interests: Dict[str, List[Dict[str, Any]]] = {}
        self.item_metadata: Dict[str, Dict[str, Any]] = {}
        
        self.popular_items: List[str] = []
        self.is_loaded = False
        
        self.metrics: EngineMetrics = EngineMetrics()
        self._health_status: EngineHealthStatus = EngineHealthStatus.UNLOADED
        
        self._retry_config: RetryConfig = RetryConfig(
            max_attempts=getattr(settings, 'OFFLINE_ENGINE_RECOVERY_ATTEMPTS', 3),
            initial_delay_ms=100.0,
            max_delay_ms=5000.0,
            multiplier=2.0
        )
        
        self._max_consecutive_errors: int = getattr(
            settings, 'OFFLINE_ENGINE_MAX_CONSECUTIVE_ERRORS', 5
        )
        self._memory_limit_mb: float = getattr(
            settings, 'OFFLINE_ENGINE_MEMORY_LIMIT_MB', 512.0
        )
        self._auto_restart: bool = getattr(
            settings, 'OFFLINE_ENGINE_AUTO_RESTART', True
        )
        
        self._health_check_interval: int = getattr(
            settings, 'OFFLINE_ENGINE_HEALTH_CHECK_INTERVAL', 60
        )
        self._last_health_check: Optional[datetime] = None
        
        self._lock: threading.Lock = threading.Lock()
        
        logger.info(f"Offline Recommendation Engine initialized, model path: {self.model_path}")
    
    def get_health_status(self) -> EngineHealthStatus:
        """
        获取引擎健康状态
        
        Returns:
            引擎健康状态枚举
        """
        with self._lock:
            return self._health_status
    
    def get_metrics(self) -> Dict[str, Any]:
        """
        获取引擎运行时指标
        
        Returns:
            指标字典
        """
        with self._lock:
            return {
                "total_inferences": self.metrics.total_inferences,
                "successful_inferences": self.metrics.successful_inferences,
                "failed_inferences": self.metrics.failed_inferences,
                "consecutive_errors": self.metrics.consecutive_errors,
                "last_inference_time": self.metrics.last_inference_time.isoformat() if self.metrics.last_inference_time else None,
                "last_error": self.metrics.last_error,
                "last_error_time": self.metrics.last_error_time.isoformat() if self.metrics.last_error_time else None,
                "avg_inference_time_ms": self.metrics.avg_inference_time_ms,
                "memory_usage_mb": self.metrics.memory_usage_mb,
                "model_load_time_ms": self.metrics.model_load_time_ms,
                "health_status": self._health_status.value,
                "is_loaded": self.is_loaded,
                "user_count": len(self.user_embeddings),
                "item_count": len(self.item_embeddings)
            }
    
    def _calculate_retry_delay(self, attempt: int) -> float:
        """
        计算重试延迟（指数退避）
        
        Args:
            attempt: 当前尝试次数（从0开始）
            
        Returns:
            延迟毫秒数
        """
        if self._retry_config.exponential:
            delay = self._retry_config.initial_delay_ms * (
                self._retry_config.multiplier ** attempt
            )
        else:
            delay = self._retry_config.initial_delay_ms * (attempt + 1)
        
        delay = min(delay, self._retry_config.max_delay_ms)
        
        if self._retry_config.jitter:
            import random
            jitter_amount = random.uniform(0, delay * 0.1)
            delay += jitter_amount
        
        return delay
    
    def _execute_with_retry(
        self,
        func: Callable[..., Any],
        *args,
        **kwargs
    ) -> Any:
        """
        带重试机制执行函数
        
        Args:
            func: 要执行的函数
            *args: 位置参数
            **kwargs: 关键字参数
            
        Returns:
            函数执行结果
            
        Raises:
            最后一次尝试的异常
        """
        last_exception: Optional[Exception] = None
        
        for attempt in range(self._retry_config.max_attempts):
            try:
                return func(*args, **kwargs)
                
            except self._retry_config.retry_on as e:
                last_exception = e
                
                if attempt < self._retry_config.max_attempts - 1:
                    delay_ms = self._calculate_retry_delay(attempt)
                    delay_sec = delay_ms / 1000.0
                    
                    logger.warning(
                        f"Attempt {attempt + 1}/{self._retry_config.max_attempts} "
                        f"failed for {func.__name__}, retrying in {delay_ms:.2f}ms. "
                        f"Error: {str(e)}"
                    )
                    
                    time.sleep(delay_sec)
                else:
                    logger.error(
                        f"All {self._retry_config.max_attempts} attempts "
                        f"failed for {func.__name__}. Last error: {str(e)}"
                    )
        
        if last_exception:
            raise last_exception
        
        raise Exception("Retry failed without exception")
    
    def _record_success(self, inference_time_ms: float = 0.0) -> None:
        """
        记录成功的推理
        
        Args:
            inference_time_ms: 推理耗时（毫秒）
        """
        with self._lock:
            self.metrics.total_inferences += 1
            self.metrics.successful_inferences += 1
            self.metrics.consecutive_errors = 0
            self.metrics.last_inference_time = datetime.now()
            
            if self.metrics.total_inferences == 1:
                self.metrics.avg_inference_time_ms = inference_time_ms
            else:
                alpha = 0.1
                self.metrics.avg_inference_time_ms = (
                    alpha * inference_time_ms +
                    (1 - alpha) * self.metrics.avg_inference_time_ms
                )
            
            if self._health_status in [EngineHealthStatus.DEGRADED, EngineHealthStatus.UNHEALTHY]:
                self._health_status = EngineHealthStatus.HEALTHY
                logger.info("Engine health status restored to HEALTHY")
    
    def _record_failure(self, error_message: str) -> None:
        """
        记录失败的推理
        
        Args:
            error_message: 错误信息
        """
        with self._lock:
            self.metrics.total_inferences += 1
            self.metrics.failed_inferences += 1
            self.metrics.consecutive_errors += 1
            self.metrics.last_error = error_message
            self.metrics.last_error_time = datetime.now()
            
            if self.metrics.consecutive_errors >= self._max_consecutive_errors:
                self._health_status = EngineHealthStatus.UNHEALTHY
                logger.error(
                    f"Engine health status changed to UNHEALTHY. "
                    f"Consecutive errors: {self.metrics.consecutive_errors}"
                )
                
                if self._auto_restart and self.is_loaded:
                    logger.info("Attempting auto-recovery due to unhealthy status")
                    self._try_auto_recover()
            else:
                self._health_status = EngineHealthStatus.DEGRADED
    
    def _try_auto_recover(self) -> bool:
        """
        尝试自动恢复引擎
        
        Returns:
            是否恢复成功
        """
        try:
            logger.info("Starting auto-recovery process...")
            
            self._cleanup_resources()
            
            gc.collect()
            
            success = self.load_model()
            
            if success:
                self._health_status = EngineHealthStatus.HEALTHY
                self.metrics.consecutive_errors = 0
                logger.info("Auto-recovery successful")
                return True
            else:
                logger.error("Auto-recovery failed")
                return False
                
        except Exception as e:
            logger.error(f"Auto-recovery failed with exception: {str(e)}")
            return False
    
    def _estimate_memory_usage(self) -> float:
        """
        估算当前内存使用量（MB）
        
        Returns:
            内存使用量（MB）
        """
        total_bytes = 0
        
        for emb in self.user_embeddings.values():
            if isinstance(emb, np.ndarray):
                total_bytes += emb.nbytes
        
        for emb in self.item_embeddings.values():
            if isinstance(emb, np.ndarray):
                total_bytes += emb.nbytes
        
        return total_bytes / (1024 * 1024)
    
    def _cleanup_resources(self) -> None:
        """
        清理资源
        """
        logger.info("Cleaning up engine resources...")
        
        self.user_embeddings.clear()
        self.item_embeddings.clear()
        self.user_interests.clear()
        self.item_metadata.clear()
        self.popular_items.clear()
        self.is_loaded = False
        
        gc.collect()
        
        logger.info("Resources cleaned up")
    
    def check_memory_usage(self) -> Tuple[bool, float]:
        """
        检查内存使用情况
        
        Returns:
            (是否超出限制, 当前内存使用量MB)
        """
        current_usage = self._estimate_memory_usage()
        self.metrics.memory_usage_mb = current_usage
        
        is_over_limit = current_usage > self._memory_limit_mb
        
        if is_over_limit:
            logger.warning(
                f"Memory usage exceeds limit: {current_usage:.2f}MB / {self._memory_limit_mb}MB"
            )
        
        return is_over_limit, current_usage
    
    def perform_health_check(self) -> Dict[str, Any]:
        """
        执行健康检查
        
        Returns:
            健康检查结果字典
        """
        self._last_health_check = datetime.now()
        
        memory_ok, memory_usage = self.check_memory_usage()
        
        health_result = {
            "timestamp": datetime.now().isoformat(),
            "health_status": self._health_status.value,
            "is_loaded": self.is_loaded,
            "memory_usage_mb": memory_usage,
            "memory_limit_mb": self._memory_limit_mb,
            "memory_ok": memory_ok,
            "consecutive_errors": self.metrics.consecutive_errors,
            "max_consecutive_errors": self._max_consecutive_errors,
            "user_count": len(self.user_embeddings),
            "item_count": len(self.item_embeddings)
        }
        
        logger.debug(f"Health check performed: {health_result}")
        
        return health_result
    
    def export_model(
        self,
        user_embeddings: Dict[str, np.ndarray],
        item_embeddings: Dict[str, np.ndarray],
        user_interests: Dict[str, List[Dict[str, Any]]],
        item_metadata: Dict[str, Dict[str, Any]]
    ) -> LightweightModel:
        logger.info("Exporting model for offline use")
        
        export_data = {
            "user_embeddings": user_embeddings,
            "item_embeddings": item_embeddings,
            "user_interests": user_interests,
            "item_metadata": item_metadata,
            "export_time": datetime.now().isoformat()
        }
        
        quantized_model = self.quantizer.quantize(export_data)
        
        os.makedirs(self.model_path, exist_ok=True)
        model_file = os.path.join(self.model_path, "offline_rec_model.json")
        
        model_info = {
            "name": quantized_model.name,
            "version": quantized_model.version,
            "format": quantized_model.format.value,
            "metadata": quantized_model.metadata,
            "created_at": quantized_model.created_at.isoformat(),
            "size_bytes": quantized_model.size_bytes,
            "is_quantized": quantized_model.is_quantized
        }
        
        with open(model_file, "w", encoding="utf-8") as f:
            json.dump(model_info, f, ensure_ascii=False, indent=2)
        
        data_file = os.path.join(self.model_path, "offline_rec_model.data")
        with open(data_file, "wb") as f:
            f.write(quantized_model.model_data)
        
        logger.info(f"Model exported to {self.model_path}, size: {quantized_model.get_size_mb():.2f} MB")
        
        return quantized_model
    
    def load_model(self) -> bool:
        logger.info("Loading offline model")
        
        start_time = time.perf_counter()
        
        model_file = os.path.join(self.model_path, "offline_rec_model.json")
        data_file = os.path.join(self.model_path, "offline_rec_model.data")
        
        if not os.path.exists(model_file) or not os.path.exists(data_file):
            logger.warning("Offline model files not found")
            self._health_status = EngineHealthStatus.UNLOADED
            return False
        
        try:
            def _do_load():
                with open(model_file, "r", encoding="utf-8") as f:
                    model_info = json.load(f)
                
                with open(data_file, "rb") as f:
                    model_data = f.read()
                
                model = LightweightModel(
                    name=model_info["name"],
                    version=model_info["version"],
                    format=ModelFormat(model_info["format"]),
                    model_data=model_data,
                    metadata=model_info.get("metadata", {}),
                    created_at=datetime.fromisoformat(model_info["created_at"]),
                    size_bytes=model_info["size_bytes"],
                    is_quantized=model_info.get("is_quantized", False)
                )
                
                loaded_data = self.quantizer.dequantize(model)
                
                self.user_embeddings = loaded_data.get("user_embeddings", {})
                self.item_embeddings = loaded_data.get("item_embeddings", {})
                self.user_interests = loaded_data.get("user_interests", {})
                self.item_metadata = loaded_data.get("item_metadata", {})
                
                item_scores = {}
                for item_id, meta in self.item_metadata.items():
                    item_scores[item_id] = meta.get("popularity", 0.5)
                
                sorted_items = sorted(item_scores.keys(), key=lambda x: item_scores[x], reverse=True)
                self.popular_items = sorted_items[:100]
                
                return True
            
            success = self._execute_with_retry(_do_load)
            
            if success:
                load_time_ms = (time.perf_counter() - start_time) * 1000
                self.metrics.model_load_time_ms = load_time_ms
                self.is_loaded = True
                self._health_status = EngineHealthStatus.HEALTHY
                
                memory_ok, memory_usage = self.check_memory_usage()
                
                logger.info(
                    f"Offline model loaded successfully. "
                    f"Users: {len(self.user_embeddings)}, "
                    f"Items: {len(self.item_embeddings)}, "
                    f"Load time: {load_time_ms:.2f}ms, "
                    f"Memory: {memory_usage:.2f}MB"
                )
                
                return True
            else:
                self._health_status = EngineHealthStatus.UNHEALTHY
                return False
                
        except Exception as e:
            logger.error(f"Failed to load offline model: {e}")
            self._record_failure(str(e))
            return False
    
    def recommend(
        self,
        user_id: str,
        top_k: int = 20,
        item_type: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        start_time = time.perf_counter()
        
        try:
            if not self.is_loaded:
                logger.warning("Offline model not loaded, returning popular items")
                result = self._get_popular_recommendations(top_k, item_type)
                inference_time_ms = (time.perf_counter() - start_time) * 1000
                self._record_success(inference_time_ms)
                return result
            
            logger.info(f"Generating offline recommendations for user {user_id}")
            
            if user_id not in self.user_embeddings:
                if user_id in self.user_interests:
                    result = self._recommend_from_interests(user_id, top_k, item_type)
                else:
                    result = self._get_popular_recommendations(top_k, item_type)
            else:
                user_emb = self.user_embeddings[user_id]
                
                scores = []
                for item_id, item_emb in self.item_embeddings.items():
                    if item_type:
                        meta = self.item_metadata.get(item_id, {})
                        if meta.get("item_type") != item_type:
                            continue
                    
                    similarity = self._compute_similarity(user_emb, item_emb)
                    interest_boost = self._get_interest_boost(user_id, item_id)
                    final_score = similarity * (1 + interest_boost * 0.3)
                    
                    scores.append((item_id, final_score))
                
                scores.sort(key=lambda x: x[1], reverse=True)
                
                result = []
                for rank, (item_id, score) in enumerate(scores[:top_k], 1):
                    meta = self.item_metadata.get(item_id, {})
                    result.append({
                        "id": f"offline_{user_id}_{item_id}",
                        "item_id": item_id,
                        "item_type": meta.get("item_type", "general"),
                        "title": meta.get("title", f"Item {item_id}"),
                        "image_url": meta.get("image_url"),
                        "score": score,
                        "rank": rank,
                        "reason": "Offline recommendation",
                        "offline": True
                    })
            
            inference_time_ms = (time.perf_counter() - start_time) * 1000
            self._record_success(inference_time_ms)
            
            logger.info(f"Generated {len(result)} offline recommendations in {inference_time_ms:.2f}ms")
            return result
            
        except Exception as e:
            self._record_failure(str(e))
            logger.error(f"Failed to generate recommendations: {str(e)}")
            
            try:
                return self._get_popular_recommendations(top_k, item_type)
            except Exception:
                return []
    
    def _compute_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        
        if norm_a == 0 or norm_b == 0:
            return 0.0
        
        return float(np.dot(a, b) / (norm_a * norm_b))
    
    def _get_interest_boost(self, user_id: str, item_id: str) -> float:
        if user_id not in self.user_interests:
            return 0.0
        
        interests = self.user_interests[user_id]
        item_meta = self.item_metadata.get(item_id, {})
        item_categories = item_meta.get("categories", [])
        
        max_boost = 0.0
        for interest in interests:
            interest_cat = interest.get("category")
            if interest_cat in item_categories:
                boost = interest.get("score", 0.5)
                if boost > max_boost:
                    max_boost = boost
        
        return max_boost
    
    def _recommend_from_interests(
        self,
        user_id: str,
        top_k: int,
        item_type: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        interests = self.user_interests.get(user_id, [])
        interests.sort(key=lambda x: x.get("score", 0), reverse=True)
        
        candidate_items = set()
        item_scores = {}
        
        for interest in interests[:10]:
            interest_cat = interest.get("category")
            interest_score = interest.get("score", 0.5)
            
            for item_id, meta in self.item_metadata.items():
                if item_type and meta.get("item_type") != item_type:
                    continue
                
                categories = meta.get("categories", [])
                if interest_cat in categories:
                    candidate_items.add(item_id)
                    item_scores[item_id] = item_scores.get(item_id, 0) + interest_score
        
        if not candidate_items:
            return self._get_popular_recommendations(top_k, item_type)
        
        sorted_items = sorted(candidate_items, key=lambda x: item_scores[x], reverse=True)
        
        recommendations = []
        for rank, item_id in enumerate(sorted_items[:top_k], 1):
            meta = self.item_metadata.get(item_id, {})
            recommendations.append({
                "id": f"offline_interest_{user_id}_{item_id}",
                "item_id": item_id,
                "item_type": meta.get("item_type", "general"),
                "title": meta.get("title", f"Item {item_id}"),
                "image_url": meta.get("image_url"),
                "score": item_scores.get(item_id, 0.5),
                "rank": rank,
                "reason": "Based on your interests",
                "offline": True
            })
        
        return recommendations
    
    def _get_popular_recommendations(
        self,
        top_k: int,
        item_type: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        recommendations = []
        count = 0
        
        for item_id in self.popular_items:
            if count >= top_k:
                break
            
            meta = self.item_metadata.get(item_id, {})
            if item_type and meta.get("item_type") != item_type:
                continue
            
            recommendations.append({
                "id": f"offline_popular_{item_id}",
                "item_id": item_id,
                "item_type": meta.get("item_type", "general"),
                "title": meta.get("title", f"Item {item_id}"),
                "image_url": meta.get("image_url"),
                "score": 1.0 - count * 0.05,
                "rank": count + 1,
                "reason": "Popular recommendation",
                "offline": True
            })
            count += 1
        
        return recommendations
    
    def update_user_profile(
        self,
        user_id: str,
        interactions: List[Dict[str, Any]]
    ) -> bool:
        if not self.is_loaded:
            return False
        
        logger.info(f"Updating offline profile for user {user_id} with {len(interactions)} interactions")
        
        if user_id not in self.user_interests:
            self.user_interests[user_id] = []
        
        for interaction in interactions:
            item_id = interaction.get("item_id")
            action = interaction.get("action", "view")
            
            if item_id in self.item_metadata:
                meta = self.item_metadata[item_id]
                categories = meta.get("categories", [])
                
                for category in categories:
                    existing = None
                    for interest in self.user_interests[user_id]:
                        if interest.get("category") == category:
                            existing = interest
                            break
                    
                    if existing:
                        existing["score"] = min(1.0, existing.get("score", 0.5) + 0.1)
                        existing["last_updated"] = datetime.now().isoformat()
                    else:
                        self.user_interests[user_id].append({
                            "category": category,
                            "score": 0.5,
                            "first_seen": datetime.now().isoformat(),
                            "last_updated": datetime.now().isoformat()
                        })
        
        if user_id not in self.user_embeddings and len(interactions) >= 5:
            self._build_user_embedding_from_interactions(user_id, interactions)
        
        return True
    
    def _build_user_embedding_from_interactions(
        self,
        user_id: str,
        interactions: List[Dict[str, Any]]
    ):
        item_embeddings = []
        
        for interaction in interactions:
            item_id = interaction.get("item_id")
            if item_id in self.item_embeddings:
                score = interaction.get("score", 1.0)
                item_embeddings.append(self.item_embeddings[item_id] * score)
        
        if item_embeddings:
            self.user_embeddings[user_id] = np.mean(item_embeddings, axis=0)
            logger.info(f"Built embedding for new user {user_id}")


offline_engine = OfflineRecommendationEngine()
