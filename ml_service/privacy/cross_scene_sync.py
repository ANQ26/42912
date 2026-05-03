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


@dataclass
class SyncMessage:
    """
    同步消息
    用于实时同步通道传递偏好变化
    """
    
    message_id: str
    user_id: str
    
    source_scenario: ScenarioType
    target_scenarios: List[ScenarioType]
    
    interest_change: Dict[str, Any]
    change_type: str
    
    priority: int = 0
    timestamp: datetime = field(default_factory=datetime.now)
    
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def get_key(self) -> str:
        """
        获取消息唯一键
        
        Returns:
            键字符串
        """
        return f"{self.user_id}:{self.source_scenario.value}:{self.timestamp.isoformat()}"


@dataclass
class IncrementalSyncState:
    """
    增量同步状态
    跟踪用户在各场景的增量变化
    """
    
    user_id: str
    
    last_full_sync_at: Optional[datetime] = None
    
    scenario_deltas: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    
    pending_messages: List[SyncMessage] = field(default_factory=list)
    
    total_incremental_syncs: int = 0
    last_incremental_sync_at: Optional[datetime] = None
    
    def record_delta(
        self,
        scenario: str,
        category: str,
        delta: float,
        metadata: Dict[str, Any] = None
    ) -> None:
        """
        记录增量变化
        
        Args:
            scenario: 场景
            category: 类别
            delta: 变化量
            metadata: 元数据
        """
        if scenario not in self.scenario_deltas:
            self.scenario_deltas[scenario] = {}
        
        if category not in self.scenario_deltas[scenario]:
            self.scenario_deltas[scenario][category] = {
                "total_delta": 0.0,
                "count": 0,
                "last_delta_at": None,
                "history": []
            }
        
        delta_info = {
            "delta": delta,
            "timestamp": datetime.now().isoformat(),
            "metadata": metadata or {}
        }
        
        self.scenario_deltas[scenario][category]["total_delta"] += delta
        self.scenario_deltas[scenario][category]["count"] += 1
        self.scenario_deltas[scenario][category]["last_delta_at"] = datetime.now()
        self.scenario_deltas[scenario][category]["history"].append(delta_info)
        
        if len(self.scenario_deltas[scenario][category]["history"]) > 50:
            self.scenario_deltas[scenario][category]["history"] = (
                self.scenario_deltas[scenario][category]["history"][-50:]
            )
    
    def get_accumulated_deltas(
        self,
        scenario: str = None
    ) -> Dict[str, Dict[str, float]]:
        """
        获取累积的增量变化
        
        Args:
            scenario: 可选的场景过滤
            
        Returns:
            累积变化字典
        """
        result = {}
        
        scenarios = [scenario] if scenario else self.scenario_deltas.keys()
        
        for sc in scenarios:
            if sc not in self.scenario_deltas:
                continue
            
            result[sc] = {}
            for category, data in self.scenario_deltas[sc].items():
                result[sc][category] = data["total_delta"]
        
        return result
    
    def clear_deltas(self, scenario: str = None) -> None:
        """
        清除增量变化
        
        Args:
            scenario: 可选的场景过滤
        """
        if scenario:
            if scenario in self.scenario_deltas:
                del self.scenario_deltas[scenario]
        else:
            self.scenario_deltas.clear()


class RealTimeSyncChannel:
    """
    实时同步通道
    建立场景间兴趣数据的实时同步通道
    
    核心功能：
    1. 消息队列管理 - 管理待同步的消息
    2. 优先级处理 - 高优先级消息优先处理
    3. 批量处理 - 支持消息批量处理
    4. 失败重试 - 同步失败自动重试
    5. 状态监控 - 监控同步通道状态
    """
    
    def __init__(self):
        self.message_queues: Dict[int, List[SyncMessage]] = {
            0: [],  # 高优先级
            1: [],  # 中优先级
            2: []   # 低优先级
        }
        
        self.processed_messages: Set[str] = set()
        
        self.failed_messages: List[Dict[str, Any]] = []
        
        self.sync_handlers: Dict[str, Callable] = {}
        
        self.max_queue_size: int = getattr(
            settings, 'REAL_TIME_SYNC_MAX_QUEUE_SIZE', 1000
        )
        
        self.max_retries: int = getattr(
            settings, 'REAL_TIME_SYNC_MAX_RETRIES', 3
        )
        
        self.batch_size: int = getattr(
            settings, 'REAL_TIME_SYNC_BATCH_SIZE', 10
        )
        
        self.sync_engine = cross_scene_sync_engine
        
        self.user_incremental_states: Dict[str, IncrementalSyncState] = {}
        
        logger.info(
            f"RealTimeSyncChannel initialized. "
            f"Max queue size: {self.max_queue_size}, "
            f"Batch size: {self.batch_size}, "
            f"Max retries: {self.max_retries}"
        )
    
    def _get_or_create_incremental_state(
        self,
        user_id: str
    ) -> IncrementalSyncState:
        """
        获取或创建用户增量状态
        
        Args:
            user_id: 用户ID
            
        Returns:
            IncrementalSyncState
        """
        if user_id not in self.user_incremental_states:
            self.user_incremental_states[user_id] = IncrementalSyncState(
                user_id=user_id
            )
        return self.user_incremental_states[user_id]
    
    def publish(
        self,
        user_id: str,
        source_scenario: ScenarioType,
        interest_change: Dict[str, Any],
        change_type: str = "update",
        target_scenarios: List[ScenarioType] = None,
        priority: int = 1,
        metadata: Dict[str, Any] = None
    ) -> SyncMessage:
        """
        发布同步消息
        
        Args:
            user_id: 用户ID
            source_scenario: 源场景
            interest_change: 兴趣变化数据
            change_type: 变化类型（update, add, remove）
            target_scenarios: 目标场景列表（None表示所有相关场景）
            priority: 优先级（0=高, 1=中, 2=低）
            metadata: 额外元数据
            
        Returns:
            SyncMessage
        """
        if target_scenarios is None:
            target_scenarios = [
                t for t, _ in self.sync_engine.mapping_repo.get_target_scenarios(source_scenario)
            ]
        
        if not target_scenarios:
            logger.debug(
                f"No target scenarios found for {source_scenario.value}, "
                f"skipping sync for user {user_id}"
            )
        
        message = SyncMessage(
            message_id=f"sync_{datetime.now().strftime('%Y%m%d%H%M%S%f')}_{user_id[:8]}",
            user_id=user_id,
            source_scenario=source_scenario,
            target_scenarios=target_scenarios,
            interest_change=interest_change,
            change_type=change_type,
            priority=priority,
            metadata=metadata or {}
        )
        
        queue = self.message_queues.get(priority, self.message_queues[1])
        
        total_queued = sum(len(q) for q in self.message_queues.values())
        if total_queued >= self.max_queue_size:
            logger.warning(
                f"Sync queue is full ({total_queued}/{self.max_queue_size}), "
                f"dropping oldest low-priority messages"
            )
            self._trim_queues()
        
        queue.append(message)
        
        logger.debug(
            f"Published sync message: {message.message_id} "
            f"for user {user_id}, "
            f"source: {source_scenario.value}, "
            f"targets: {[t.value for t in target_scenarios]}"
        )
        
        return message
    
    def _trim_queues(self) -> None:
        """
        裁剪队列，移除旧的低优先级消息
        """
        while sum(len(q) for q in self.message_queues.values()) > self.max_queue_size * 0.8:
            if self.message_queues[2]:
                self.message_queues[2].pop(0)
            elif self.message_queues[1]:
                self.message_queues[1].pop(0)
            else:
                break
    
    def process_next_batch(
        self,
        batch_size: int = None
    ) -> List[Dict[str, Any]]:
        """
        处理下一批消息
        
        Args:
            batch_size: 批量大小
            
        Returns:
            处理结果列表
        """
        if batch_size is None:
            batch_size = self.batch_size
        
        messages_to_process = []
        
        for priority in [0, 1, 2]:
            queue = self.message_queues[priority]
            while queue and len(messages_to_process) < batch_size:
                message = queue.pop(0)
                
                if message.message_id in self.processed_messages:
                    continue
                
                messages_to_process.append(message)
        
        if not messages_to_process:
            return []
        
        results = []
        
        for message in messages_to_process:
            result = self._process_single_message(message)
            results.append(result)
            
            if result.get("success"):
                self.processed_messages.add(message.message_id)
                
                if len(self.processed_messages) > 10000:
                    self.processed_messages = set(list(self.processed_messages)[-5000:])
            else:
                self._handle_failed_message(message, result)
        
        return results
    
    def _process_single_message(
        self,
        message: SyncMessage
    ) -> Dict[str, Any]:
        """
        处理单个同步消息
        
        Args:
            message: 同步消息
            
        Returns:
            处理结果
        """
        try:
            interest_change = message.interest_change
            category = interest_change.get("category", "general")
            score_delta = interest_change.get("score_delta", 0.0)
            
            sync_events = []
            
            for target_scenario in message.target_scenarios:
                source_interest = {
                    "category": category,
                    "sub_category": interest_change.get("sub_category", "general"),
                    "score": interest_change.get("new_score", 0.5),
                    "confidence": interest_change.get("confidence", 0.5),
                    "tags": interest_change.get("tags", [])
                }
                
                events = self.sync_engine.sync_preference(
                    user_id=message.user_id,
                    source_scenario=message.source_scenario,
                    source_interest=source_interest,
                    trigger_reason=f"realtime_sync:{message.change_type}"
                )
                
                sync_events.extend(events)
                
                incremental_state = self._get_or_create_incremental_state(message.user_id)
                incremental_state.record_delta(
                    scenario=target_scenario.value,
                    category=category,
                    delta=score_delta * 0.3,
                    metadata={
                        "source_scenario": message.source_scenario.value,
                        "message_id": message.message_id
                    }
                )
                incremental_state.last_incremental_sync_at = datetime.now()
                incremental_state.total_incremental_syncs += 1
            
            logger.debug(
                f"Processed sync message {message.message_id}: "
                f"{len(sync_events)} sync events generated"
            )
            
            return {
                "success": True,
                "message_id": message.message_id,
                "user_id": message.user_id,
                "sync_events_count": len(sync_events),
                "target_scenarios": [t.value for t in message.target_scenarios],
                "processed_at": datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(
                f"Error processing sync message {message.message_id}: {str(e)}",
                exc_info=True
            )
            return {
                "success": False,
                "message_id": message.message_id,
                "user_id": message.user_id,
                "error": str(e),
                "failed_at": datetime.now().isoformat()
            }
    
    def _handle_failed_message(
        self,
        message: SyncMessage,
        result: Dict[str, Any]
    ) -> None:
        """
        处理失败的消息
        
        Args:
            message: 同步消息
            result: 处理结果
        """
        failed_record = {
            "message": message,
            "error": result.get("error"),
            "failed_at": datetime.now(),
            "retry_count": 0
        }
        
        self.failed_messages.append(failed_record)
        
        if len(self.failed_messages) > 500:
            self.failed_messages = self.failed_messages[-250:]
    
    def retry_failed_messages(self) -> List[Dict[str, Any]]:
        """
        重试失败的消息
        
        Returns:
            重试结果列表
        """
        if not self.failed_messages:
            return []
        
        results = []
        messages_to_retry = []
        
        for record in self.failed_messages[:]:
            if record["retry_count"] >= self.max_retries:
                continue
            
            record["retry_count"] += 1
            messages_to_retry.append(record)
        
        for record in messages_to_retry:
            message = record["message"]
            result = self._process_single_message(message)
            
            if result.get("success"):
                self.failed_messages.remove(record)
            
            results.append({
                "message_id": message.message_id,
                "retry_attempt": record["retry_count"],
                "success": result.get("success"),
                "error": result.get("error")
            })
        
        logger.info(
            f"Retried {len(messages_to_retry)} failed messages, "
            f"{sum(1 for r in results if r.get('success'))} succeeded"
        )
        
        return results
    
    def register_handler(
        self,
        scenario_type: str,
        handler: Callable
    ) -> None:
        """
        注册同步处理器
        
        Args:
            scenario_type: 场景类型
            handler: 处理器函数
        """
        self.sync_handlers[scenario_type] = handler
        logger.info(f"Registered sync handler for scenario: {scenario_type}")
    
    def get_channel_status(self) -> Dict[str, Any]:
        """
        获取通道状态
        
        Returns:
            状态字典
        """
        queue_sizes = {
            "high_priority": len(self.message_queues[0]),
            "medium_priority": len(self.message_queues[1]),
            "low_priority": len(self.message_queues[2]),
            "total": sum(len(q) for q in self.message_queues.values())
        }
        
        return {
            "queue_sizes": queue_sizes,
            "processed_messages_count": len(self.processed_messages),
            "failed_messages_count": len(self.failed_messages),
            "registered_handlers": list(self.sync_handlers.keys()),
            "config": {
                "max_queue_size": self.max_queue_size,
                "batch_size": self.batch_size,
                "max_retries": self.max_retries
            }
        }
    
    def get_incremental_sync_summary(
        self,
        user_id: str
    ) -> Dict[str, Any]:
        """
        获取用户增量同步摘要
        
        Args:
            user_id: 用户ID
            
        Returns:
            增量同步摘要
        """
        state = self._get_or_create_incremental_state(user_id)
        
        accumulated_deltas = state.get_accumulated_deltas()
        
        return {
            "user_id": user_id,
            "last_full_sync_at": (
                state.last_full_sync_at.isoformat() 
                if state.last_full_sync_at else None
            ),
            "last_incremental_sync_at": (
                state.last_incremental_sync_at.isoformat()
                if state.last_incremental_sync_at else None
            ),
            "total_incremental_syncs": state.total_incremental_syncs,
            "pending_messages_count": len(state.pending_messages),
            "accumulated_deltas": accumulated_deltas,
            "scenarios_with_changes": list(accumulated_deltas.keys())
        }
    
    def trigger_full_sync(
        self,
        user_id: str,
        user_profile: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        触发全量同步
        
        Args:
            user_id: 用户ID
            user_profile: 用户画像
            
        Returns:
            同步结果
        """
        state = self._get_or_create_incremental_state(user_id)
        
        interests = user_profile.get("interests", [])
        
        total_syncs = 0
        
        for interest in interests:
            category = interest.get("category", "general")
            
            for scenario in ScenarioType:
                source_interest = {
                    "category": category,
                    "sub_category": interest.get("sub_category", "general"),
                    "score": interest.get("score", 0.5),
                    "confidence": interest.get("confidence", 0.5)
                }
                
                events = self.sync_engine.sync_preference(
                    user_id=user_id,
                    source_scenario=scenario,
                    source_interest=source_interest,
                    trigger_reason="full_sync"
                )
                
                total_syncs += len(events)
        
        state.last_full_sync_at = datetime.now()
        state.clear_deltas()
        
        logger.info(
            f"Full sync triggered for user {user_id}: "
            f"{total_syncs} sync events generated"
        )
        
        return {
            "success": True,
            "user_id": user_id,
            "full_sync_at": datetime.now().isoformat(),
            "interests_processed": len(interests),
            "sync_events_generated": total_syncs
        }


real_time_sync_channel = RealTimeSyncChannel()
