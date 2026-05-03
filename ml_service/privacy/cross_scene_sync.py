"""
跨场景偏好自动同步模块（Cross-Scene Preference Sync）
实现用户在不同场景下的偏好自动同步和迁移

核心概念：
1. 场景（Scenario）：不同的内容类型，如新闻、课程、电影、服务等
2. 偏好迁移（Preference Transfer）：用户在一个场景的兴趣可以影响其他场景的推荐
3. 知识图谱关联：不同场景的实体可能通过知识图谱关联
4. 同步策略：实时同步、批量同步、条件触发同步

应用场景：
- 用户在新闻场景频繁阅读"人工智能"相关内容 → 自动提升课程场景"AI课程"的兴趣
- 用户在电影场景喜欢"科幻电影" → 自动提升游戏场景"科幻游戏"的兴趣
- 用户在服务场景关注"健身服务" → 自动提升健康场景"运动资讯"的兴趣
"""

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

import numpy as np

from ml_service.config import settings
from ml_service.logger import logger


class ScenarioType(Enum):
    """
    场景类型
    """
    NEWS = "news"
    COURSE = "course"
    MOVIE = "movie"
    SERVICE = "service"
    GAME = "game"
    MUSIC = "music"
    BOOK = "book"
    FOOD = "food"
    TRAVEL = "travel"
    HEALTH = "health"
    FINANCE = "finance"
    TECH = "tech"
    LIFESTYLE = "lifestyle"
    EDUCATION = "education"


class SyncStrategy(Enum):
    """
    同步策略
    """
    REAL_TIME = "real_time"
    BATCH = "batch"
    CONDITIONAL = "conditional"
    MANUAL = "manual"


class TransferDirection(Enum):
    """
    迁移方向
    """
    FORWARD = "forward"
    BACKWARD = "backward"
    BIDIRECTIONAL = "bidirectional"


@dataclass
class ScenarioMapping:
    """
    场景映射关系
    定义不同场景之间的关联和迁移规则
    """
    source_scenario: ScenarioType
    target_scenario: ScenarioType
    
    transfer_strength: float = 0.3
    transfer_direction: TransferDirection = TransferDirection.BIDIRECTIONAL
    
    category_mappings: List[Dict[str, Any]] = field(default_factory=list)
    
    entity_relation_types: List[str] = field(default_factory=list)
    
    tags: List[str] = field(default_factory=list)
    
    def get_transfer_score(self, source_category: str, target_category: str) -> float:
        """
        获取特定类别的迁移分数
        
        Args:
            source_category: 源场景类别
            target_category: 目标场景类别
            
        Returns:
            迁移分数 0-1
        """
        for mapping in self.category_mappings:
            if (mapping.get("source_category") == source_category and
                mapping.get("target_category") == target_category):
                return mapping.get("strength", self.transfer_strength)
        
        return self.transfer_strength * 0.5  # 默认较低的迁移强度


@dataclass
class SyncEvent:
    """
    同步事件
    记录一次偏好同步的详细信息
    """
    event_id: str
    user_id: str
    
    source_scenario: ScenarioType
    target_scenario: ScenarioType
    
    source_interest: Dict[str, Any]
    target_interest: Dict[str, Any]
    
    transfer_strength: float
    actual_impact: float
    
    triggered_by: str
    triggered_at: datetime
    
    reason: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class UserSyncState:
    """
    用户同步状态
    记录用户跨场景同步的状态和历史
    """
    user_id: str
    
    last_sync_at: Optional[datetime] = None
    sync_count: int = 0
    
    scenario_impacts: Dict[str, Dict[str, float]] = field(default_factory=dict)
    
    recent_events: List[SyncEvent] = field(default_factory=list)
    
    pending_syncs: List[Dict[str, Any]] = field(default_factory=list)


class ScenarioMappingRepository:
    """
    场景映射仓库
    预定义各场景之间的关联关系
    """
    
    def __init__(self):
        self.mappings: Dict[Tuple[ScenarioType, ScenarioType], ScenarioMapping] = {}
        self._initialize_default_mappings()
    
    def _initialize_default_mappings(self) -> None:
        """
        初始化默认场景映射
        """
        
        # 新闻 → 课程：相似主题迁移
        self._add_mapping(
            source=ScenarioType.NEWS,
            target=ScenarioType.COURSE,
            strength=0.35,
            category_mappings=[
                {"source_category": "tech", "target_category": "programming", "strength": 0.5},
                {"source_category": "tech", "target_category": "data_science", "strength": 0.45},
                {"source_category": "finance", "target_category": "investment", "strength": 0.5},
                {"source_category": "health", "target_category": "wellness", "strength": 0.4},
                {"source_category": "business", "target_category": "management", "strength": 0.45},
            ],
            entity_relations=["related_to", "same_topic", "prerequisite_for"],
            tags=["learning", "education", "knowledge_transfer"]
        )
        
        # 电影 → 游戏：相似类型迁移
        self._add_mapping(
            source=ScenarioType.MOVIE,
            target=ScenarioType.GAME,
            strength=0.4,
            category_mappings=[
                {"source_category": "sci-fi", "target_category": "sci-fi", "strength": 0.6},
                {"source_category": "action", "target_category": "action", "strength": 0.55},
                {"source_category": "fantasy", "target_category": "fantasy", "strength": 0.5},
                {"source_category": "horror", "target_category": "horror", "strength": 0.45},
                {"source_category": "comedy", "target_category": "casual", "strength": 0.35},
            ],
            entity_relations=["same_genre", "adaptation", "inspired_by"],
            tags=["entertainment", "gaming", "similar_taste"]
        )
        
        # 服务 → 健康：生活服务相关
        self._add_mapping(
            source=ScenarioType.SERVICE,
            target=ScenarioType.HEALTH,
            strength=0.3,
            category_mappings=[
                {"source_category": "fitness", "target_category": "exercise", "strength": 0.5},
                {"source_category": "beauty", "target_category": "skincare", "strength": 0.4},
                {"source_category": "medical", "target_category": "healthcare", "strength": 0.45},
                {"source_category": "nutrition", "target_category": "diet", "strength": 0.35},
            ],
            entity_relations=["improves", "related_to", "supports"],
            tags=["health", "lifestyle", "wellness"]
        )
        
        # 新闻 → 财经：资讯到投资
        self._add_mapping(
            source=ScenarioType.NEWS,
            target=ScenarioType.FINANCE,
            strength=0.3,
            category_mappings=[
                {"source_category": "market", "target_category": "stocks", "strength": 0.5},
                {"source_category": "economy", "target_category": "investment", "strength": 0.45},
                {"source_category": "business", "target_category": "entrepreneurship", "strength": 0.4},
                {"source_category": "tech", "target_category": "crypto", "strength": 0.35},
            ],
            entity_relations=["affects", "related_to", "impacts"],
            tags=["finance", "investment", "market"]
        )
        
        # 科技 → 游戏：技术到娱乐
        self._add_mapping(
            source=ScenarioType.TECH,
            target=ScenarioType.GAME,
            strength=0.25,
            category_mappings=[
                {"source_category": "ai", "target_category": "strategy", "strength": 0.35},
                {"source_category": "vr", "target_category": "vr_games", "strength": 0.5},
                {"source_category": "hardware", "target_category": "pc_games", "strength": 0.3},
            ],
            entity_relations=["uses_technology", "enables", "innovates"],
            tags=["tech", "gaming", "innovation"]
        )
        
        # 旅游 → 生活方式
        self._add_mapping(
            source=ScenarioType.TRAVEL,
            target=ScenarioType.LIFESTYLE,
            strength=0.35,
            category_mappings=[
                {"source_category": "international", "target_category": "culture", "strength": 0.45},
                {"source_category": "adventure", "target_category": "outdoor", "strength": 0.4},
                {"source_category": "luxury", "target_category": "fashion", "strength": 0.35},
            ],
            entity_relations=["inspires", "relates_to", "enhances"],
            tags=["travel", "lifestyle", "culture"]
        )
        
        # 美食 → 健康
        self._add_mapping(
            source=ScenarioType.FOOD,
            target=ScenarioType.HEALTH,
            strength=0.3,
            category_mappings=[
                {"source_category": "healthy", "target_category": "nutrition", "strength": 0.5},
                {"source_category": "home_cooking", "target_category": "home_life", "strength": 0.35},
            ],
            entity_relations=["nourishes", "benefits", "relates_to"],
            tags=["food", "health", "nutrition"]
        )
        
        # 教育 → 课程
        self._add_mapping(
            source=ScenarioType.EDUCATION,
            target=ScenarioType.COURSE,
            strength=0.6,
            category_mappings=[
                {"source_category": "programming", "target_category": "coding", "strength": 0.7},
                {"source_category": "language", "target_category": "language_learning", "strength": 0.65},
                {"source_category": "design", "target_category": "creative", "strength": 0.6},
            ],
            entity_relations=["is_type_of", "contains", "teaches"],
            tags=["education", "learning", "course"]
        )
        
        # 音乐 → 电影（相似品味）
        self._add_mapping(
            source=ScenarioType.MUSIC,
            target=ScenarioType.MOVIE,
            strength=0.3,
            category_mappings=[
                {"source_category": "classical", "target_category": "drama", "strength": 0.35},
                {"source_category": "electronic", "target_category": "sci-fi", "strength": 0.4},
                {"source_category": "rock", "target_category": "action", "strength": 0.35},
            ],
            entity_relations=["similar_vibe", "soundtrack_for", "complementary"],
            tags=["music", "movie", "entertainment"]
        )
        
        logger.info(f"Initialized {len(self.mappings)} scenario mappings")
    
    def _add_mapping(
        self,
        source: ScenarioType,
        target: ScenarioType,
        strength: float,
        category_mappings: List[Dict[str, Any]],
        entity_relations: List[str],
        tags: List[str],
        direction: TransferDirection = TransferDirection.BIDIRECTIONAL
    ) -> None:
        """
        添加场景映射
        
        Args:
            source: 源场景
            target: 目标场景
            strength: 迁移强度
            category_mappings: 类别映射
            entity_relations: 实体关系类型
            tags: 标签
            direction: 迁移方向
        """
        mapping = ScenarioMapping(
            source_scenario=source,
            target_scenario=target,
            transfer_strength=strength,
            transfer_direction=direction,
            category_mappings=category_mappings,
            entity_relation_types=entity_relations,
            tags=tags
        )
        
        self.mappings[(source, target)] = mapping
        
        # 如果是双向，添加反向映射（强度略微降低）
        if direction == TransferDirection.BIDIRECTIONAL:
            reverse_mapping = ScenarioMapping(
                source_scenario=target,
                target_scenario=source,
                transfer_strength=strength * 0.8,
                transfer_direction=TransferDirection.BIDIRECTIONAL,
                category_mappings=self._reverse_category_mappings(category_mappings),
                entity_relation_types=entity_relations,
                tags=tags
            )
            
            self.mappings[(target, source)] = reverse_mapping
    
    def _reverse_category_mappings(
        self,
        mappings: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        反向类别映射
        
        Args:
            mappings: 原始映射
            
        Returns:
            反向映射
        """
        reversed_mappings = []
        
        for mapping in mappings:
            reversed_mappings.append({
                "source_category": mapping.get("target_category"),
                "target_category": mapping.get("source_category"),
                "strength": mapping.get("strength", 0.3) * 0.8
            })
        
        return reversed_mappings
    
    def get_mapping(
        self,
        source: ScenarioType,
        target: ScenarioType
    ) -> Optional[ScenarioMapping]:
        """
        获取场景映射
        
        Args:
            source: 源场景
            target: 目标场景
            
        Returns:
            ScenarioMapping 或 None
        """
        return self.mappings.get((source, target))
    
    def get_target_scenarios(
        self,
        source: ScenarioType
    ) -> List[Tuple[ScenarioType, ScenarioMapping]]:
        """
        获取源场景的所有目标场景
        
        Args:
            source: 源场景
            
        Returns:
            (目标场景, 映射) 列表
        """
        targets = []
        
        for (src, tgt), mapping in self.mappings.items():
            if src == source:
                targets.append((tgt, mapping))
        
        return targets
    
    def find_possible_transfers(
        self,
        source_scenario: ScenarioType,
        source_category: str
    ) -> List[Tuple[ScenarioType, str, float]]:
        """
        查找可能的偏好迁移
        
        Args:
            source_scenario: 源场景
            source_category: 源类别
            
        Returns:
            (目标场景, 目标类别, 迁移强度) 列表
        """
        transfers = []
        
        for target_scenario, mapping in self.get_target_scenarios(source_scenario):
            for category_mapping in mapping.category_mappings:
                if category_mapping.get("source_category") == source_category:
                    transfers.append((
                        target_scenario,
                        category_mapping.get("target_category"),
                        category_mapping.get("strength", mapping.transfer_strength)
                    ))
            
            if not transfers or mapping.transfer_strength > 0.2:
                transfers.append((
                    target_scenario,
                    "general",
                    mapping.transfer_strength * 0.5
                ))
        
        return transfers


class CrossSceneSyncEngine:
    """
    跨场景同步引擎
    负责执行偏好迁移和同步
    """
    
    def __init__(self):
        self.mapping_repo = ScenarioMappingRepository()
        
        self.user_states: Dict[str, UserSyncState] = {}
        
        self.sync_strategy: SyncStrategy = getattr(
            settings, 'CROSS_SCENE_SYNC_STRATEGY', SyncStrategy.REAL_TIME
        )
        
        self.min_transfer_threshold: float = getattr(
            settings, 'CROSS_SCENE_MIN_TRANSFER_THRESHOLD', 0.1
        )
        
        self.max_transfer_strength: float = getattr(
            settings, 'CROSS_SCENE_MAX_TRANSFER_STRENGTH', 0.5
        )
        
        self.max_history_events: int = getattr(
            settings, 'CROSS_SCENE_MAX_HISTORY_EVENTS', 100
        )
        
        # 知识图谱关联（可选）
        self.use_knowledge_graph: bool = getattr(
            settings, 'CROSS_SCENE_USE_KNOWLEDGE_GRAPH', False
        )
        
        logger.info(
            f"CrossSceneSyncEngine initialized. "
            f"Strategy: {self.sync_strategy.value}, "
            f"Min threshold: {self.min_transfer_threshold}"
        )
    
    def _get_or_create_user_state(self, user_id: str) -> UserSyncState:
        """
        获取或创建用户同步状态
        
        Args:
            user_id: 用户ID
            
        Returns:
            UserSyncState
        """
        if user_id not in self.user_states:
            self.user_states[user_id] = UserSyncState(user_id=user_id)
        
        return self.user_states[user_id]
    
    def sync_preference(
        self,
        user_id: str,
        source_scenario: ScenarioType,
        source_interest: Dict[str, Any],
        trigger_reason: str = "behavior_update"
    ) -> List[SyncEvent]:
        """
        同步偏好到相关场景
        
        Args:
            user_id: 用户ID
            source_scenario: 源场景
            source_interest: 源兴趣数据
            trigger_reason: 触发原因
            
        Returns:
            同步事件列表
        """
        user_state = self._get_or_create_user_state(user_id)
        
        source_score = source_interest.get("score", 0.5)
        source_category = source_interest.get("category", "general")
        source_sub_category = source_interest.get("sub_category", "general")
        
        logger.debug(
            f"Syncing preference for user {user_id}: "
            f"{source_scenario.value} -> {source_category}/{source_sub_category}, "
            f"score: {source_score:.2f}"
        )
        
        sync_events = []
        
        possible_transfers = self.mapping_repo.find_possible_transfers(
            source_scenario,
            source_category
        )
        
        if not possible_transfers:
            possible_transfers = self.mapping_repo.find_possible_transfers(
                source_scenario,
                source_sub_category
            )
        
        for target_scenario, target_category, transfer_strength in possible_transfers:
            actual_transfer_strength = min(
                transfer_strength,
                self.max_transfer_strength
            )
            
            if actual_transfer_strength < self.min_transfer_threshold:
                continue
            
            source_confidence = source_interest.get("confidence", 0.5)
            actual_impact = source_score * actual_transfer_strength * source_confidence
            
            target_interest = {
                "category": target_category,
                "sub_category": source_sub_category,
                "base_score": actual_impact,
                "transfer_source": {
                    "scenario": source_scenario.value,
                    "category": source_category,
                    "original_score": source_score,
                    "transfer_strength": actual_transfer_strength
                },
                "is_transferred": True,
                "transferred_at": datetime.now().isoformat()
            }
            
            event = SyncEvent(
                event_id=f"sync_{datetime.now().strftime('%Y%m%d%H%M%S')}_{user_id[:8]}",
                user_id=user_id,
                source_scenario=source_scenario,
                target_scenario=target_scenario,
                source_interest=source_interest,
                target_interest=target_interest,
                transfer_strength=actual_transfer_strength,
                actual_impact=actual_impact,
                triggered_by=trigger_reason,
                triggered_at=datetime.now(),
                reason=f"Transferred from {source_scenario.value} {source_category}",
                metadata={
                    "source_confidence": source_confidence,
                    "min_threshold": self.min_transfer_threshold,
                    "max_strength": self.max_transfer_strength
                }
            )
            
            sync_events.append(event)
            
            self._update_user_state(user_state, event)
            
            logger.info(
                f"Synced preference: {user_id} - "
                f"{source_scenario.value} -> {target_scenario.value}, "
                f"impact: {actual_impact:.3f}"
            )
        
        user_state.last_sync_at = datetime.now()
        user_state.sync_count += len(sync_events)
        
        return sync_events
    
    def _update_user_state(
        self,
        user_state: UserSyncState,
        event: SyncEvent
    ) -> None:
        """
        更新用户同步状态
        
        Args:
            user_state: 用户状态
            event: 同步事件
        """
        source_key = event.source_scenario.value
        target_key = event.target_scenario.value
        
        if source_key not in user_state.scenario_impacts:
            user_state.scenario_impacts[source_key] = {}
        
        if target_key not in user_state.scenario_impacts[source_key]:
            user_state.scenario_impacts[source_key][target_key] = 0.0
        
        user_state.scenario_impacts[source_key][target_key] += event.actual_impact
        
        user_state.recent_events.append(event)
        
        if len(user_state.recent_events) > self.max_history_events:
            user_state.recent_events = user_state.recent_events[-self.max_history_events:]
    
    def batch_sync(
        self,
        user_id: str,
        interests_by_scenario: Dict[ScenarioType, List[Dict[str, Any]]]
    ) -> List[SyncEvent]:
        """
        批量同步多个场景的偏好
        
        Args:
            user_id: 用户ID
            interests_by_scenario: 按场景分组的兴趣列表
            
        Returns:
            同步事件列表
        """
        all_events = []
        
        for scenario, interests in interests_by_scenario.items():
            for interest in interests:
                events = self.sync_preference(
                    user_id=user_id,
                    source_scenario=scenario,
                    source_interest=interest,
                    trigger_reason="batch_sync"
                )
                all_events.extend(events)
        
        logger.info(
            f"Batch sync completed for user {user_id}: "
            f"{len(all_events)} events generated"
        )
        
        return all_events
    
    def get_transferable_interests(
        self,
        user_id: str,
        target_scenario: ScenarioType
    ) -> List[Dict[str, Any]]:
        """
        获取可以迁移到目标场景的兴趣
        
        Args:
            user_id: 用户ID
            target_scenario: 目标场景
            
        Returns:
            可迁移的兴趣列表
        """
        user_state = self._get_or_create_user_state(user_id)
        
        transferable = []
        
        for event in user_state.recent_events:
            if event.target_scenario == target_scenario:
                transferable.append({
                    "event_id": event.event_id,
                    "source_scenario": event.source_scenario.value,
                    "source_category": event.source_interest.get("category"),
                    "target_interest": event.target_interest,
                    "actual_impact": event.actual_impact,
                    "triggered_at": event.triggered_at.isoformat(),
                    "reason": event.reason
                })
        
        transferable.sort(key=lambda x: x["actual_impact"], reverse=True)
        
        return transferable
    
    def get_user_sync_summary(self, user_id: str) -> Dict[str, Any]:
        """
        获取用户同步摘要
        
        Args:
            user_id: 用户ID
            
        Returns:
            同步摘要
        """
        user_state = self._get_or_create_user_state(user_id)
        
        scenario_impact_summary = {}
        for source, targets in user_state.scenario_impacts.items():
            scenario_impact_summary[source] = {
                "total_impact": sum(targets.values()),
                "targets": {
                    target: impact
                    for target, impact in sorted(
                        targets.items(), key=lambda x: x[1], reverse=True
                    )
                }
            }
        
        recent_events_summary = [
            {
                "event_id": e.event_id,
                "source": e.source_scenario.value,
                "target": e.target_scenario.value,
                "impact": e.actual_impact,
                "triggered_at": e.triggered_at.isoformat()
            }
            for e in user_state.recent_events[-10:]  # 最近10条
        ]
        
        return {
            "user_id": user_id,
            "last_sync_at": user_state.last_sync_at.isoformat() if user_state.last_sync_at else None,
            "total_sync_count": user_state.sync_count,
            "scenario_impacts": scenario_impact_summary,
            "recent_events": recent_events_summary,
            "pending_syncs_count": len(user_state.pending_syncs)
        }
    
    def apply_transferred_interests(
        self,
        user_profile: Dict[str, Any],
        user_id: str,
        scenario: ScenarioType
    ) -> Dict[str, Any]:
        """
        将迁移的兴趣应用到用户画像
        
        Args:
            user_profile: 原始用户画像
            user_id: 用户ID
            scenario: 目标场景
            
        Returns:
            增强后的用户画像
        """
        transferable = self.get_transferable_interests(user_id, scenario)
        
        if not transferable:
            return user_profile
        
        enhanced_profile = dict(user_profile)
        
        if "interests" not in enhanced_profile:
            enhanced_profile["interests"] = []
        
        existing_categories = {
            (i.get("category"), i.get("sub_category"))
            for i in enhanced_profile.get("interests", [])
        }
        
        for transfer in transferable:
            target_interest = transfer.get("target_interest", {})
            category = target_interest.get("category")
            sub_category = target_interest.get("sub_category")
            
            if (category, sub_category) in existing_categories:
                for interest in enhanced_profile["interests"]:
                    if (interest.get("category") == category and
                        interest.get("sub_category") == sub_category):
                        transfer_boost = transfer.get("actual_impact", 0) * 0.3
                        original_score = interest.get("score", 0.5)
                        interest["score"] = min(1.0, original_score + transfer_boost)
                        
                        if "transferred_from" not in interest:
                            interest["transferred_from"] = []
                        interest["transferred_from"].append({
                            "source": transfer.get("source_scenario"),
                            "category": transfer.get("source_category"),
                            "boost": transfer_boost,
                            "at": transfer.get("triggered_at")
                        })
                continue
            
            new_interest = {
                "category": category,
                "sub_category": sub_category,
                "score": target_interest.get("base_score", 0.3),
                "confidence": 0.5,
                "is_transferred": True,
                "transferred_from": [{
                    "source": transfer.get("source_scenario"),
                    "category": transfer.get("source_category"),
                    "impact": transfer.get("actual_impact"),
                    "at": transfer.get("triggered_at")
                }],
                "first_seen_at": datetime.now().isoformat(),
                "is_long_term": False,
                "click_count": 0,
                "view_count": 0
            }
            
            enhanced_profile["interests"].append(new_interest)
        
        if "content_preferences" not in enhanced_profile:
            enhanced_profile["content_preferences"] = {}
        
        for transfer in transferable:
            source = transfer.get("source_scenario")
            impact = transfer.get("actual_impact", 0)
            
            if source not in enhanced_profile["content_preferences"]:
                enhanced_profile["content_preferences"][source] = 0.0
            
            enhanced_profile["content_preferences"][source] = max(
                enhanced_profile["content_preferences"][source],
                impact * 0.5
            )
        
        logger.debug(
            f"Applied {len(transferable)} transferred interests to "
            f"user {user_id} profile for scenario {scenario.value}"
        )
        
        return enhanced_profile
    
    def get_scenario_statistics(self) -> Dict[str, Any]:
        """
        获取场景同步统计
        
        Returns:
            统计信息
        """
        total_users = len(self.user_states)
        total_syncs = sum(state.sync_count for state in self.user_states.values())
        
        scenario_pair_counts: Dict[Tuple[str, str], int] = {}
        
        for state in self.user_states.values():
            for event in state.recent_events:
                key = (event.source_scenario.value, event.target_scenario.value)
                scenario_pair_counts[key] = scenario_pair_counts.get(key, 0) + 1
        
        top_pairs = sorted(
            scenario_pair_counts.items(),
            key=lambda x: x[1],
            reverse=True
        )[:10]
        
        return {
            "total_users_with_sync": total_users,
            "total_sync_events": total_syncs,
            "top_scenario_pairs": [
                {"source": source, "target": target, "count": count}
                for (source, target), count in top_pairs
            ],
            "sync_strategy": self.sync_strategy.value,
            "min_transfer_threshold": self.min_transfer_threshold,
            "max_transfer_strength": self.max_transfer_strength
        }


# 全局跨场景同步引擎实例
cross_scene_sync_engine = CrossSceneSyncEngine()
