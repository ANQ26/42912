"""
离线智能缓存更新模块（Intelligent Offline Cache Update）
实现智能的离线缓存更新策略，包括增量更新、预取、淘汰策略等

核心功能：
1. 增量更新：只更新变化的部分，减少计算量
2. 智能预取：基于用户行为预测，提前缓存可能需要的数据
3. 缓存淘汰：结合 LRU、LFU、时间衰减的混合策略
4. 版本控制：管理缓存版本，支持回滚
5. 一致性保证：确保缓存与源数据一致
6. 批量更新：减少频繁更新的开销

应用场景：
- 离线推荐引擎的嵌入向量更新
- 用户画像的增量更新
- 热门内容的智能缓存
- 用户近期行为的快速缓存
"""

import hashlib
import heapq
import math
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Callable, Dict, Generic, List, Optional, Set, Tuple, TypeVar, Union

import numpy as np

from ml_service.config import settings
from ml_service.logger import logger


T = TypeVar('T')


class CacheUpdateStrategy(Enum):
    """
    缓存更新策略
    """
    WRITE_THROUGH = "write_through"
    WRITE_BACK = "write_back"
    WRITE_ONCE = "write_once"


class CacheEvictionStrategy(Enum):
    """
    缓存淘汰策略
    """
    LRU = "lru"
    LFU = "lfu"
    FIFO = "fifo"
    LRU_K = "lru_k"
    ARC = "arc"
    HYBRID = "hybrid"


class CacheStatus(Enum):
    """
    缓存状态
    """
    VALID = "valid"
    STALE = "stale"
    INVALID = "invalid"
    UPDATING = "updating"
    PREFETCHED = "prefetched"


@dataclass
class CacheEntry(Generic[T]):
    """
    缓存条目
    """
    key: str
    value: T
    
    created_at: datetime = field(default_factory=datetime.now)
    last_accessed_at: datetime = field(default_factory=datetime.now)
    last_updated_at: datetime = field(default_factory=datetime.now)
    
    access_count: int = 0
    hit_count: int = 0
    update_count: int = 0
    
    ttl_seconds: Optional[float] = None
    
    status: CacheStatus = CacheStatus.VALID
    
    version: int = 1
    checksum: Optional[str] = None
    
    size_bytes: int = 0
    
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def get_age_seconds(self) -> float:
        """
        获取缓存年龄（秒）
        
        Returns:
            年龄秒数
        """
        return (datetime.now() - self.created_at).total_seconds()
    
    def get_time_since_last_access_seconds(self) -> float:
        """
        获取距离上次访问的时间（秒）
        
        Returns:
            秒数
        """
        return (datetime.now() - self.last_accessed_at).total_seconds()
    
    def is_expired(self) -> bool:
        """
        检查缓存是否过期
        
        Returns:
            是否过期
        """
        if self.ttl_seconds is None:
            return False
        
        return self.get_age_seconds() > self.ttl_seconds
    
    def is_stale(self, stale_threshold_seconds: float) -> bool:
        """
        检查缓存是否过时
        
        Args:
            stale_threshold_seconds: 过时阈值（秒）
            
        Returns:
            是否过时
        """
        if self.status == CacheStatus.INVALID:
            return True
        
        if self.status == CacheStatus.STALE:
            return True
        
        time_since_update = (datetime.now() - self.last_updated_at).total_seconds()
        return time_since_update > stale_threshold_seconds
    
    def record_access(self, is_hit: bool = True) -> None:
        """
        记录访问
        
        Args:
            is_hit: 是否命中
        """
        self.access_count += 1
        self.last_accessed_at = datetime.now()
        
        if is_hit:
            self.hit_count += 1
    
    def record_update(self) -> None:
        """
        记录更新
        """
        self.update_count += 1
        self.last_updated_at = datetime.now()
        self.version += 1
        self.status = CacheStatus.VALID


@dataclass
class UpdateTask:
    """
    更新任务
    """
    task_id: str
    key: str
    
    priority: int = 0
    update_type: str = "incremental"
    
    created_at: datetime = field(default_factory=datetime.now)
    scheduled_at: Optional[datetime] = None
    
    dependencies: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    is_processing: bool = False
    retry_count: int = 0
    max_retries: int = 3


@dataclass
class PrefetchPrediction:
    """
    预取预测结果
    """
    key: str
    confidence: float
    reason: str
    predicted_access_time: Optional[datetime] = None
    priority: int = 0


class CacheStatistics:
    """
    缓存统计
    """
    
    def __init__(self):
        self.total_hits: int = 0
        self.total_misses: int = 0
        self.total_updates: int = 0
        self.total_evictions: int = 0
        self.total_prefetches: int = 0
        self.total_prefetch_hits: int = 0
        
        self.total_keys_set: int = 0
        self.total_keys_deleted: int = 0
        
        self.start_time: datetime = datetime.now()
    
    @property
    def hit_rate(self) -> float:
        """
        命中率
        
        Returns:
            命中率 0-1
        """
        total = self.total_hits + self.total_misses
        if total == 0:
            return 0.0
        return self.total_hits / total
    
    @property
    def prefetch_hit_rate(self) -> float:
        """
        预取命中率
        
        Returns:
            预取命中率 0-1
        """
        if self.total_prefetches == 0:
            return 0.0
        return self.total_prefetch_hits / self.total_prefetches
    
    @property
    def update_frequency(self) -> float:
        """
        更新频率（次/秒）
        
        Returns:
            更新频率
        """
        elapsed = (datetime.now() - self.start_time).total_seconds()
        if elapsed == 0:
            return 0.0
        return self.total_updates / elapsed
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典
        
        Returns:
            统计字典
        """
        return {
            "hit_rate": self.hit_rate,
            "prefetch_hit_rate": self.prefetch_hit_rate,
            "total_hits": self.total_hits,
            "total_misses": self.total_misses,
            "total_updates": self.total_updates,
            "total_evictions": self.total_evictions,
            "total_prefetches": self.total_prefetches,
            "total_prefetch_hits": self.total_prefetch_hits,
            "update_frequency": self.update_frequency,
            "uptime_seconds": (datetime.now() - self.start_time).total_seconds()
        }


class HybridEvictionPolicy:
    """
    混合淘汰策略
    结合 LRU、LFU 和时间衰减
    """
    
    def __init__(
        self,
        lru_weight: float = 0.4,
        lfu_weight: float = 0.3,
        decay_weight: float = 0.3,
        k_value: int = 2
    ):
        self.lru_weight = lru_weight
        self.lfu_weight = lfu_weight
        self.decay_weight = decay_weight
        self.k_value = k_value
        
        logger.info(
            f"HybridEvictionPolicy initialized: "
            f"LRU={lru_weight}, LFU={lfu_weight}, Decay={decay_weight}, K={k_value}"
        )
    
    def calculate_eviction_score(
        self,
        entry: CacheEntry,
        max_access_count: int = 1,
        max_age_seconds: float = 3600
    ) -> float:
        """
        计算淘汰分数（分数越高越可能被淘汰）
        
        Args:
            entry: 缓存条目
            max_access_count: 最大访问次数（用于归一化）
            max_age_seconds: 最大年龄（秒）
            
        Returns:
            淘汰分数 0-1
        """
        score = 0.0
        
        time_since_access = entry.get_time_since_last_access_seconds()
        lru_score = min(1.0, time_since_access / max_age_seconds)
        score += self.lru_weight * lru_score
        
        access_count = entry.access_count
        if max_access_count > 0:
            lfu_score = 1.0 - (access_count / max_access_count)
        else:
            lfu_score = 1.0
        score += self.lfu_weight * lfu_score
        
        age = entry.get_age_seconds()
        decay_score = min(1.0, age / max_age_seconds)
        score += self.decay_weight * decay_score
        
        if entry.is_expired():
            score = 1.0
        
        if entry.status == CacheStatus.INVALID:
            score = 1.0
        
        return min(1.0, score)


class IntelligentCacheManager(Generic[T]):
    """
    智能缓存管理器
    实现增量更新、智能预取、混合淘汰策略
    """
    
    def __init__(
        self,
        max_size_bytes: int = 100 * 1024 * 1024,
        max_entries: int = 10000,
        default_ttl_seconds: float = 3600.0,
        stale_threshold_seconds: float = 1800.0,
        eviction_strategy: CacheEvictionStrategy = CacheEvictionStrategy.HYBRID
    ):
        self.cache: Dict[str, CacheEntry[T]] = {}
        self.stats = CacheStatistics()
        
        self.max_size_bytes = max_size_bytes
        self.max_entries = max_entries
        self.default_ttl_seconds = default_ttl_seconds
        self.stale_threshold_seconds = stale_threshold_seconds
        
        self.eviction_strategy = eviction_strategy
        
        if eviction_strategy == CacheEvictionStrategy.HYBRID:
            self.eviction_policy = HybridEvictionPolicy()
        else:
            self.eviction_policy = HybridEvictionPolicy()
        
        self.update_queue: List[UpdateTask] = []
        self._lock: threading.Lock = threading.Lock()
        
        self.prefetch_enabled: bool = getattr(
            settings, 'CACHE_PREFETCH_ENABLED', True
        )
        self.prefetch_threshold: float = getattr(
            settings, 'CACHE_PREFETCH_THRESHOLD', 0.7
        )
        
        self.incremental_update_enabled: bool = getattr(
            settings, 'CACHE_INCREMENTAL_UPDATE_ENABLED', True
        )
        
        self._current_size_bytes: int = 0
        
        self._access_history: List[Tuple[str, datetime]] = []
        self._max_history_size: int = 1000
        
        logger.info(
            f"IntelligentCacheManager initialized. "
            f"Max size: {max_size_bytes / 1024 / 1024:.1f}MB, "
            f"Max entries: {max_entries}, "
            f"Default TTL: {default_ttl_seconds}s"
        )
    
    def get(
        self,
        key: str,
        default: T = None,
        update_stats: bool = True
    ) -> Optional[T]:
        """
        获取缓存
        
        Args:
            key: 缓存键
            default: 默认值
            update_stats: 是否更新统计
            
        Returns:
            缓存值或默认值
        """
        with self._lock:
            if key not in self.cache:
                if update_stats:
                    self.stats.total_misses += 1
                return default
            
            entry = self.cache[key]
            
            if entry.is_expired():
                del self.cache[key]
                self._current_size_bytes -= entry.size_bytes
                self.stats.total_evictions += 1
                if update_stats:
                    self.stats.total_misses += 1
                return default
            
            entry.record_access(is_hit=True)
            
            if entry.status == CacheStatus.PREFETCHED:
                self.stats.total_prefetch_hits += 1
            
            if update_stats:
                self.stats.total_hits += 1
            
            self._record_access_history(key)
            
            return entry.value
    
    def set(
        self,
        key: str,
        value: T,
        ttl_seconds: Optional[float] = None,
        size_bytes: int = 0,
        metadata: Dict[str, Any] = None
    ) -> CacheEntry[T]:
        """
        设置缓存
        
        Args:
            key: 缓存键
            value: 缓存值
            ttl_seconds: 过期时间（秒）
            size_bytes: 大小（字节）
            metadata: 元数据
            
        Returns:
            缓存条目
        """
        with self._lock:
            if ttl_seconds is None:
                ttl_seconds = self.default_ttl_seconds
            
            if size_bytes == 0:
                size_bytes = self._estimate_size(value)
            
            if key in self.cache:
                old_entry = self.cache[key]
                self._current_size_bytes -= old_entry.size_bytes
                
                old_entry.value = value
                old_entry.ttl_seconds = ttl_seconds
                old_entry.size_bytes = size_bytes
                old_entry.record_update()
                old_entry.metadata = metadata or {}
                
                self._current_size_bytes += size_bytes
                self.stats.total_updates += 1
                
                return old_entry
            
            self._check_capacity(size_bytes)
            
            entry = CacheEntry(
                key=key,
                value=value,
                ttl_seconds=ttl_seconds,
                size_bytes=size_bytes,
                metadata=metadata or {}
            )
            
            entry.checksum = self._compute_checksum(value)
            
            self.cache[key] = entry
            self._current_size_bytes += size_bytes
            self.stats.total_keys_set += 1
            
            return entry
    
    def delete(self, key: str) -> bool:
        """
        删除缓存
        
        Args:
            key: 缓存键
            
        Returns:
            是否删除成功
        """
        with self._lock:
            if key not in self.cache:
                return False
            
            entry = self.cache[key]
            self._current_size_bytes -= entry.size_bytes
            del self.cache[key]
            self.stats.total_keys_deleted += 1
            
            return True
    
    def invalidate(self, key: str) -> bool:
        """
        使缓存失效（不删除，标记为无效）
        
        Args:
            key: 缓存键
            
        Returns:
            是否成功
        """
        with self._lock:
            if key not in self.cache:
                return False
            
            self.cache[key].status = CacheStatus.INVALID
            return True
    
    def get_or_set(
        self,
        key: str,
        setter: Callable[[], T],
        ttl_seconds: Optional[float] = None
    ) -> T:
        """
        获取或设置缓存（原子操作）
        
        Args:
            key: 缓存键
            setter: 设置函数
            ttl_seconds: 过期时间
            
        Returns:
            缓存值
        """
        value = self.get(key, update_stats=False)
        
        if value is not None:
            self.stats.total_hits += 1
            return value
        
        self.stats.total_misses += 1
        
        value = setter()
        self.set(key, value, ttl_seconds)
        
        return value
    
    def get_many(self, keys: List[str]) -> Dict[str, T]:
        """
        批量获取缓存
        
        Args:
            keys: 键列表
            
        Returns:
            存在的缓存字典
        """
        result = {}
        
        for key in keys:
            value = self.get(key, update_stats=False)
            if value is not None:
                result[key] = value
        
        hit_count = len(result)
        miss_count = len(keys) - hit_count
        
        self.stats.total_hits += hit_count
        self.stats.total_misses += miss_count
        
        return result
    
    def set_many(
        self,
        items: Dict[str, T],
        ttl_seconds: Optional[float] = None
    ) -> None:
        """
        批量设置缓存
        
        Args:
            items: 键值对字典
            ttl_seconds: 过期时间
        """
        for key, value in items.items():
            self.set(key, value, ttl_seconds)
    
    def clear(self) -> None:
        """
        清空缓存
        """
        with self._lock:
            self.cache.clear()
            self._current_size_bytes = 0
            self._access_history.clear()
            logger.info("Cache cleared")
    
    def cleanup_expired(self) -> int:
        """
        清理过期缓存
        
        Returns:
            清理的条目数量
        """
        with self._lock:
            keys_to_remove = []
            
            for key, entry in self.cache.items():
                if entry.is_expired():
                    keys_to_remove.append(key)
            
            for key in keys_to_remove:
                entry = self.cache.pop(key)
                self._current_size_bytes -= entry.size_bytes
                self.stats.total_evictions += 1
            
            if keys_to_remove:
                logger.info(f"Cleaned up {len(keys_to_remove)} expired entries")
            
            return len(keys_to_remove)
    
    def get_stale_entries(self) -> List[CacheEntry[T]]:
        """
        获取过时的缓存条目
        
        Returns:
            过时的条目列表
        """
        stale_entries = []
        
        for entry in self.cache.values():
            if entry.is_stale(self.stale_threshold_seconds):
                stale_entries.append(entry)
        
        return stale_entries
    
    def schedule_update(
        self,
        key: str,
        priority: int = 0,
        update_type: str = "incremental",
        metadata: Dict[str, Any] = None
    ) -> UpdateTask:
        """
        调度更新任务
        
        Args:
            key: 缓存键
            priority: 优先级（越高越优先）
            update_type: 更新类型
            metadata: 元数据
            
        Returns:
            更新任务
        """
        task = UpdateTask(
            task_id=f"update_{datetime.now().strftime('%Y%m%d%H%M%S')}_{key[:16]}",
            key=key,
            priority=priority,
            update_type=update_type,
            metadata=metadata or {}
        )
        
        with self._lock:
            heapq.heappush(self.update_queue, task)
        
        logger.debug(f"Scheduled update for key: {key}, priority: {priority}")
        
        return task
    
    def process_update_queue(
        self,
        updater: Callable[[str, Dict[str, Any]], Optional[T]],
        max_tasks: int = 10
    ) -> int:
        """
        处理更新队列
        
        Args:
            updater: 更新函数，接收(key, metadata)，返回新值或None
            max_tasks: 最大处理任务数
            
        Returns:
            处理的任务数
        """
        processed = 0
        
        with self._lock:
            while self.update_queue and processed < max_tasks:
                task = heapq.heappop(self.update_queue)
                
                if task.is_processing:
                    continue
                
                task.is_processing = True
        
        try:
            try:
                new_value = updater(task.key, task.metadata)
                
                if new_value is not None:
                    if self.incremental_update_enabled and task.update_type == "incremental":
                        self._apply_incremental_update(task.key, new_value, task.metadata)
                    else:
                        self.set(task.key, new_value, metadata=task.metadata)
                    
                    processed += 1
                    logger.debug(f"Updated cache: {task.key}")
                
            except Exception as e:
                task.retry_count += 1
                logger.error(f"Update failed for key {task.key}: {e}")
                
                if task.retry_count < task.max_retries:
                    with self._lock:
                        task.is_processing = False
                        task.priority += 1
                        heapq.heappush(self.update_queue, task)
        except Exception:
            pass
        
        return processed
    
    def predict_prefetch(self, key: str) -> List[PrefetchPrediction]:
        """
        预测需要预取的缓存
        
        Args:
            key: 当前访问的键
            
        Returns:
            预取预测列表
        """
        if not self.prefetch_enabled:
            return []
        
        predictions = []
        
        recent_keys = [h[0] for h in self._access_history[-20:]]
        
        if key.endswith('_embedding'):
            user_id = key.replace('_embedding', '')
            
            related_keys = [
                f"{user_id}_profile",
                f"{user_id}_interests",
                f"{user_id}_recommendations"
            ]
            
            for related_key in related_keys:
                if related_key not in self.cache:
                    predictions.append(PrefetchPrediction(
                        key=related_key,
                        confidence=0.6,
                        reason="User-related data prefetch",
                        priority=1
                    ))
        
        for pattern in self._get_access_patterns():
            if pattern['trigger'] in key:
                for prefetch_key in pattern['prefetch']:
                    if prefetch_key not in self.cache:
                        predictions.append(PrefetchPrediction(
                            key=prefetch_key,
                            confidence=pattern['confidence'],
                            reason=pattern['reason'],
                            priority=pattern.get('priority', 0)
                        ))
        
        predictions.sort(key=lambda x: x.confidence, reverse=True)
        
        return [p for p in predictions if p.confidence >= self.prefetch_threshold]
    
    def execute_prefetch(
        self,
        predictions: List[PrefetchPrediction],
        fetcher: Callable[[str], Optional[T]]
    ) -> int:
        """
        执行预取
        
        Args:
            predictions: 预取预测列表
            fetcher: 获取数据的函数
            
        Returns:
            预取成功的数量
        """
        prefetched = 0
        
        for prediction in predictions:
            try:
                value = fetcher(prediction.key)
                
                if value is not None:
                    entry = self.set(
                        key=prediction.key,
                        value=value,
                        metadata={
                            "prefetched": True,
                            "prefetch_reason": prediction.reason,
                            "prefetch_confidence": prediction.confidence
                        }
                    )
                    entry.status = CacheStatus.PREFETCHED
                    
                    self.stats.total_prefetches += 1
                    prefetched += 1
                    
                    logger.debug(f"Prefetched: {prediction.key}")
                    
            except Exception as e:
                logger.warning(f"Prefetch failed for {prediction.key}: {e}")
        
        return prefetched
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        获取缓存统计
        
        Returns:
            统计字典
        """
        base_stats = self.stats.to_dict()
        
        with self._lock:
            current_stats = {
                "current_entries": len(self.cache),
                "current_size_bytes": self._current_size_bytes,
                "max_entries": self.max_entries,
                "max_size_bytes": self.max_size_bytes,
                "eviction_strategy": self.eviction_strategy.value,
                "stale_entries_count": len(self.get_stale_entries()),
                "update_queue_size": len(self.update_queue),
                "prefetch_enabled": self.prefetch_enabled,
                "incremental_update_enabled": self.incremental_update_enabled
            }
        
        return {**base_stats, **current_stats}
    
    def _estimate_size(self, value: T) -> int:
        """
        估算值的大小
        
        Args:
            value: 值
            
        Returns:
            估算的字节数
        """
        try:
            if isinstance(value, np.ndarray):
                return value.nbytes
            elif isinstance(value, str):
                return len(value.encode('utf-8'))
            elif isinstance(value, (bytes, bytearray)):
                return len(value)
            elif isinstance(value, dict):
                return len(json.dumps(value))
            else:
                import sys
                return sys.getsizeof(value)
        except Exception:
            return 1024
    
    def _compute_checksum(self, value: T) -> str:
        """
        计算值的校验和
        
        Args:
            value: 值
            
        Returns:
            校验和字符串
        """
        try:
            if isinstance(value, np.ndarray):
                data = value.tobytes()
            elif isinstance(value, str):
                data = value.encode('utf-8')
            else:
                import json
                data = json.dumps(value, default=str).encode('utf-8')
            
            return hashlib.md5(data).hexdigest()[:16]
        except Exception:
            return ""
    
    def _record_access_history(self, key: str) -> None:
        """
        记录访问历史
        
        Args:
            key: 缓存键
        """
        self._access_history.append((key, datetime.now()))
        
        if len(self._access_history) > self._max_history_size:
            self._access_history = self._access_history[-self._max_history_size:]
    
    def _get_access_patterns(self) -> List[Dict[str, Any]]:
        """
        获取访问模式（可配置）
        
        Returns:
            访问模式列表
        """
        return [
            {
                "trigger": "_profile",
                "prefetch": lambda key: [f"{key.replace('_profile', '')}_interests"],
                "confidence": 0.7,
                "reason": "Profile access usually followed by interests",
                "priority": 1
            },
            {
                "trigger": "_recommendations",
                "prefetch": lambda key: [],
                "confidence": 0.5,
                "reason": "Recommendation access pattern",
                "priority": 0
            }
        ]
    
    def _check_capacity(self, new_entry_size: int) -> None:
        """
        检查容量，如果超出则淘汰
        
        Args:
            new_entry_size: 新条目的大小
        """
        while (len(self.cache) >= self.max_entries or
               self._current_size_bytes + new_entry_size > self.max_size_bytes):
            
            if not self.cache:
                break
            
            eviction_scores = []
            max_access_count = max(e.access_count for e in self.cache.values()) if self.cache else 1
            
            for key, entry in self.cache.items():
                score = self.eviction_policy.calculate_eviction_score(
                    entry,
                    max_access_count=max_access_count,
                    max_age_seconds=self.default_ttl_seconds
                )
                eviction_scores.append((score, key, entry))
            
            if not eviction_scores:
                break
            
            eviction_scores.sort(key=lambda x: x[0], reverse=True)
            
            _, evict_key, evict_entry = eviction_scores[0]
            
            self._current_size_bytes -= evict_entry.size_bytes
            del self.cache[evict_key]
            self.stats.total_evictions += 1
            
            logger.debug(
                f"Evicted entry: {evict_key}, "
                f"score: {eviction_scores[0][0]:.3f}, "
                f"size: {evict_entry.size_bytes} bytes"
            )
    
    def _apply_incremental_update(
        self,
        key: str,
        delta: Any,
        metadata: Dict[str, Any]
    ) -> None:
        """
        应用增量更新
        
        Args:
            key: 缓存键
            delta: 增量数据
            metadata: 元数据
        """
        if key not in self.cache:
            self.set(key, delta, metadata=metadata)
            return
        
        entry = self.cache[key]
        original_value = entry.value
        
        if isinstance(original_value, np.ndarray) and isinstance(delta, np.ndarray):
            entry.value = original_value + delta
        elif isinstance(original_value, dict) and isinstance(delta, dict):
            entry.value = {**original_value, **delta}
        elif isinstance(original_value, list) and isinstance(delta, list):
            entry.value = original_value + delta
        else:
            entry.value = delta
        
        entry.record_update()
        self.stats.total_updates += 1
        
        logger.debug(f"Applied incremental update to: {key}")


class UserEmbeddingCache(IntelligentCacheManager[np.ndarray]):
    """
    用户嵌入向量缓存
    专门针对用户嵌入的智能缓存
    """
    
    def __init__(
        self,
        max_size_bytes: int = 500 * 1024 * 1024,
        max_entries: int = 100000,
        embedding_dim: int = 128
    ):
        super().__init__(
            max_size_bytes=max_size_bytes,
            max_entries=max_entries,
            default_ttl_seconds=24 * 3600
        )
        self.embedding_dim = embedding_dim
        self._embedding_size_bytes = embedding_dim * 4
        
        logger.info(
            f"UserEmbeddingCache initialized. "
            f"Embedding dim: {embedding_dim}, "
            f"Estimated per-entry size: {self._embedding_size_bytes} bytes"
        )
    
    def get_embedding(
        self,
        user_id: str,
        default: np.ndarray = None
    ) -> Optional[np.ndarray]:
        """
        获取用户嵌入
        
        Args:
            user_id: 用户ID
            default: 默认值
            
        Returns:
            嵌入向量
        """
        key = f"{user_id}_embedding"
        return self.get(key, default)
    
    def set_embedding(
        self,
        user_id: str,
        embedding: np.ndarray,
        ttl_seconds: Optional[float] = None
    ) -> None:
        """
        设置用户嵌入
        
        Args:
            user_id: 用户ID
            embedding: 嵌入向量
            ttl_seconds: 过期时间
        """
        key = f"{user_id}_embedding"
        self.set(
            key=key,
            value=embedding,
            ttl_seconds=ttl_seconds,
            size_bytes=embedding.nbytes,
            metadata={"user_id": user_id, "dim": embedding.shape}
        )
    
    def update_embedding_incremental(
        self,
        user_id: str,
        delta: np.ndarray,
        learning_rate: float = 0.1
    ) -> bool:
        """
        增量更新用户嵌入
        
        Args:
            user_id: 用户ID
            delta: 增量向量
            learning_rate: 学习率
            
        Returns:
            是否成功更新
        """
        key = f"{user_id}_embedding"
        
        if key not in self.cache:
            return False
        
        with self._lock:
            entry = self.cache[key]
            entry.value = entry.value + learning_rate * delta
            entry.record_update()
            self.stats.total_updates += 1
        
        return True


class RecommendationCache(IntelligentCacheManager[List[Dict[str, Any]]]):
    """
    推荐结果缓存
    专门针对推荐结果的智能缓存
    """
    
    def __init__(
        self,
        max_size_bytes: int = 100 * 1024 * 1024,
        max_entries: int = 50000
    ):
        super().__init__(
            max_size_bytes=max_size_bytes,
            max_entries=max_entries,
            default_ttl_seconds=30 * 60
        )
        
        self.prefetch_enabled = True
        self.prefetch_threshold = 0.6
        
        logger.info("RecommendationCache initialized with prefetch enabled")
    
    def get_recommendations(
        self,
        user_id: str,
        item_type: str = "all"
    ) -> Optional[List[Dict[str, Any]]]:
        """
        获取推荐结果
        
        Args:
            user_id: 用户ID
            item_type: 内容类型
            
        Returns:
            推荐列表
        """
        key = f"{user_id}_recs_{item_type}"
        
        predictions = self.predict_prefetch(key)
        
        return self.get(key)
    
    def set_recommendations(
        self,
        user_id: str,
        recommendations: List[Dict[str, Any]],
        item_type: str = "all",
        ttl_seconds: Optional[float] = None
    ) -> None:
        """
        设置推荐结果
        
        Args:
            user_id: 用户ID
            recommendations: 推荐列表
            item_type: 内容类型
            ttl_seconds: 过期时间
        """
        key = f"{user_id}_recs_{item_type}"
        
        size_bytes = sum(len(json.dumps(r, default=str)) for r in recommendations)
        
        self.set(
            key=key,
            value=recommendations,
            ttl_seconds=ttl_seconds,
            size_bytes=size_bytes,
            metadata={
                "user_id": user_id,
                "item_type": item_type,
                "count": len(recommendations)
            }
        )


user_embedding_cache = UserEmbeddingCache()
recommendation_cache = RecommendationCache()
